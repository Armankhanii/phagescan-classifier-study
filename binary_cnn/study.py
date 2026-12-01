import csv
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TEST_GROUP = "tsb_2024-07-03"
SEED = 42
EPOCHS = 30
DROPOUT = 0.30
LABELS = ("Ineffective", "Effective")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.set_num_threads(min(4, torch.get_num_threads()))
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_test_dataset(plan):
    manifest = ROOT / plan["manifest"]
    if file_hash(manifest) != plan["manifest_sha256"]:
        raise ValueError("The test dataset manifest does not match the release.")
    samples = read_csv(manifest)
    group_counts = Counter(row["group"] for row in samples)
    labels = Counter(row["reference_class"] for row in samples)
    if group_counts != {TEST_GROUP: 144} or labels != {"Effective": 48, "Ineffective": 96}:
        raise ValueError(f"Expected the 144 labelled crops for {TEST_GROUP}.")
    if len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Each test crop must have a unique sample ID.")

    images = np.empty((len(samples), 128, 128, 3), dtype=np.uint8)
    for i, row in enumerate(samples):
        path = DATA / row["crop_path"]
        if file_hash(path) != row["crop_sha256"]:
            raise ValueError(f"Crop has changed: {row['sample_id']}")
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
            images[i] = np.asarray(rgb)[:, :, ::-1]
    inputs = (torch.from_numpy(images).permute(0, 3, 1, 2)
              .to(device=DEVICE, dtype=torch.float32, memory_format=torch.channels_last)
              .div_(255))
    targets = torch.tensor([LABELS.index(row["reference_class"]) for row in samples], device=DEVICE)
    return samples, inputs, targets


def build_model():
    torch.manual_seed(SEED)
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(DROPOUT), nn.Linear(32, 2),
    )
    for layer in model:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    if sum(p.numel() for p in model.parameters()) != 5154:
        raise ValueError("Unexpected parameter count for the reduced CNN.")
    return model.to(device=DEVICE, memory_format=torch.channels_last)


def score(model, inputs, targets, indices):
    model.eval()
    losses, probabilities = [], []
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for batch in indices.split(128):
            logits = model(inputs[batch].contiguous(memory_format=torch.channels_last))
            losses.append(loss_fn(logits, targets[batch]))
            probabilities.append(logits.softmax(dim=1))
    scores = torch.cat(probabilities)
    loss = torch.stack(losses).sum().item() / len(indices)
    if not math.isfinite(loss) or not torch.isfinite(scores).all():
        raise RuntimeError("Evaluation produced non-finite results.")
    return loss, scores.cpu().numpy()


def predict_rows(model, samples, inputs, targets, indices, fold):
    loss, scores = score(model, inputs, targets, torch.as_tensor(indices, device=DEVICE))
    rows = [
        dict(fold=fold, sample_id=samples[i]["sample_id"], group=samples[i]["group"],
             photo_id=samples[i]["photo_id"], well_id=samples[i]["well_id"],
             reference_class=samples[i]["reference_class"],
             predicted_class=LABELS[int(probs.argmax())], p_effective=float(probs[1]))
        for i, probs in zip(indices, scores, strict=True)
    ]
    return loss, rows


def metrics(rows, name):
    y = np.array([row["reference_class"] == "Effective" for row in rows])
    p = np.array([row["predicted_class"] == "Effective" for row in rows])
    scores = np.array([row["p_effective"] for row in rows])
    tp = int((y & p).sum())
    tn = int((~y & ~p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    both_classes = sensitivity is not None and specificity is not None
    return dict(
        group=name, n=len(y), effective=tp+fn, ineffective=tn+fp, tp=tp, tn=tn, fp=fp, fn=fn,
        accuracy=(tp+tn)/len(y), sensitivity=sensitivity, specificity=specificity,
        balanced_accuracy=(sensitivity+specificity)/2 if both_classes else None,
        precision=tp/(tp+fp) if tp+fp else None,
        f1=2*tp/(2*tp+fp+fn) if tp+fn else None,
        roc_auc=float(roc_auc_score(y, scores)) if both_classes else None,
        average_precision=float(average_precision_score(y, scores)) if both_classes else None,
    )


def evaluate_test_group():
    plan = json.loads((RESULTS / "experiment_plan.json").read_text(encoding="utf-8"))
    saved = plan["checkpoint"]
    path = ROOT / saved["path"]
    if (plan["test_group"] != TEST_GROUP or saved["epoch"] != EPOCHS
            or file_hash(path) != saved["sha256"]):
        raise ValueError(f"Unexpected checkpoint for {TEST_GROUP}.")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    if (tuple(state["class_order"]) != LABELS or state["selected_epoch"] != EPOCHS
            or state["dropout"] != DROPOUT):
        raise ValueError(f"Unexpected checkpoint metadata for {TEST_GROUP}.")

    samples, inputs, targets = load_test_dataset(plan)
    model = build_model()
    model.load_state_dict(state["model_state_dict"])
    loss, rows = predict_rows(model, samples, inputs, targets, np.arange(len(samples)), TEST_GROUP)
    report = {"test": dict(**metrics(rows, TEST_GROUP), cross_entropy=loss)}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "outputs" / "evaluation" / f"{stamp}_{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    write_csv(output / "test_predictions.csv", rows)
    write_json(output / "results.json", report)
    return report, output
