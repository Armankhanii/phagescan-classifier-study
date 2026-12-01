# PhageScan classifier study

This repository accompanies *Point-of-need, field compatible, colorimetric phage screening platform for rapid susceptibility profiling of multidrug resistant bacteria*. It covers the AI and automated image-analysis part of the paper, including a three-class RGB demonstration and a binary convolutional neural network (CNN) evaluation. The DOI link will be added as soon as the paper is published.

## Setup

Use Python 3.12. From the repository root, install the dependencies in a Python environment for this project.

```sh
python -m pip install -r requirements.txt
```

## Test the binary CNN

The **TSB group captured on July 3, 2024** (`tsb_2024-07-03`) is available **for testing only**. It contains 144 well crops, with 48 labelled Effective and 96 labelled Ineffective. The study held out this group from both training and validation in the fold that evaluated it.

**Use the epoch-30 checkpoint at [`binary_cnn/checkpoints/tsb_2024-07-03/model.pt`](binary_cnn/checkpoints/tsb_2024-07-03/model.pt).** It is the model trained for this held-out group. The notebook loads this checkpoint automatically.

1. From the repository root, start Jupyter with `python -m notebook`.
2. Open [`binary_cnn/evaluate.ipynb`](binary_cnn/evaluate.ipynb) and run all cells.
3. Compare the output under `binary_cnn/outputs/evaluation/` with the reference predictions and metrics in `binary_cnn/results/`.

The reference result for this group is **100% accuracy** and **100% specificity**, with 48 true positives, 96 true negatives, and zero errors. Effective is the positive class. This group is one of the 11 held-out groups reported in the paper.

## Full 11-fold CNN study records

The [training and validation history](binary_cnn/outputs/reference_training/epoch_histories.csv) reports accuracy and cross-entropy loss at each of the 30 epochs for all 11 folds. The [full study results](binary_cnn/results/all_folds/) include the fold and sample assignments, test and validation predictions, and overall and per-group metrics. Across all 11 held-out groups, the CNN achieved **99.19% test accuracy** and **100% specificity** on 2,107 crops.

## Run the three-class RGB demo

```sh
python rgb_demo/phagescan_rgb_3class.py
```

The script reads the 96 well crops in `rgb_demo/segmented_wells/` and writes `rgb_demo/outputs/rgb_predictions.csv`. Compare it with [`rgb_demo/expected_results.csv`](rgb_demo/expected_results.csv), which records 40 Effective, 16 Moderately Effective, and 40 Ineffective predictions along with the RGB peak values and distances.

The rule uses cutoffs of 60 and 160 for the distance between RGB channel peaks. An unreadable or completely black image stops the batch and identifies the affected file. The script saves the CSV once it has scored the full batch.
