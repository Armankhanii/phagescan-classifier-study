import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "segmented_wells"
DEFAULT_OUTPUT = BASE_DIR / "outputs" / "rgb_predictions.csv"
REFERENCE_CSV = BASE_DIR / "expected_results.csv"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _calc_rgb_peak(histogram):
    return int(np.argmax(histogram.flatten()[1:])) + 1


def _calculate_rgb_histogram(path):
    encoded = path.read_bytes()
    if not encoded:
        raise ValueError(f"Unreadable image: {path}")
    try:
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError(f"Unreadable image: {path}") from exc
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    if not image.any():
        raise ValueError(f"Completely black well cannot be scored: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    peaks = {}
    for index, channel in enumerate(("r", "g", "b")):
        histogram = cv2.calcHist([image], [index], None, [256], [0, 256])
        peaks[channel] = _calc_rgb_peak(histogram)
    return peaks


def _classify_well_rgb(distance):
    if distance < 60:
        return "Effective"
    if distance < 160:
        return "Moderately Effective"
    return "Ineffective"


def classify_folder(folder, output):
    if not folder.is_dir():
        raise ValueError(f"Input folder not found: {folder}")
    if output.resolve() == REFERENCE_CSV.resolve() or output.suffix.lower() != ".csv":
        raise ValueError("Choose a separate CSV path for generated results.")

    rows = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        peaks = _calculate_rgb_histogram(path)
        r, g, b = peaks["r"], peaks["g"], peaks["b"]
        distance = np.sqrt((b - g)**2 + (g - r)**2 + (b - r)**2)
        rows.append([path.name, r, g, b, distance, _classify_well_rgb(distance)])
    if not rows:
        raise ValueError(f"No PNG or JPEG well crops found: {folder}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", suffix=".tmp",
                                dir=output.parent, delete=False) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(["Filename", "Red peak", "Green peak", "Blue peak",
                             "RGB distance", "Classification"])
            writer.writerows(rows)
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Classify individual well crops with the fixed RGB rule.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Folder of pre-cropped well images.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination for generated predictions.")
    args = parser.parse_args()
    try:
        classify_folder(args.input, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
