# PhageScan classifier study

This repository accompanies *Point-of-need, field compatible, colorimetric phage screening platform for rapid susceptibility profiling of multidrug resistant bacteria*. It brings together the PhageScan mobile app, its classification API, and the paper's AI and image-analysis work, including the three-class RGB demonstration and the binary convolutional neural network (CNN) evaluation. The DOI link will be added as soon as the paper is published.

## Run the PhageScan app

PhageScan captures or uploads a 96-well plate photo, sends it to the API for well segmentation and classification, and displays the predictions in an 8 × 12 grid. Users can save results to Firebase as part of an experiment.

1. Set up the backend in a Python 3.11 environment. From the repository root, run the following commands.

   ```sh
   cd api
   python -m pip install -r requirements.txt
   python -m uvicorn main:app --host 0.0.0.0 --port 8000
   ```

2. In a second terminal, start the mobile app from the repository root using Node.js and npm.

   ```sh
   cd app
   npm ci
   npm start
   ```

3. Open Expo Go or a simulator. For a physical device, put the phone and the API computer on the same Wi-Fi network. Sign in, open **Scanner**, and capture or select a local plate photo. Choose **Analyze Image (Binary)** or **Analyze Image (Multi-Class)**.

The [mobile app guide](app/README.md) covers Firebase and API connection settings. The [API guide](api/README.md) covers direct requests and tests with a locally supplied plate photo.

The app's Binary mode uses the Keras checkpoint in `api/models/`. Its Multi-Class button selects the API's three-class RGB rule with cutoffs of 10 and 25. The API also offers a four-class Keras model through `model_type=multiclass`. The paper's CNN evaluation uses the PyTorch checkpoint below, and its standalone RGB demonstration uses cutoffs of 60 and 160.

## Set up the paper's evaluation tools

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

## Acknowledgements

Sama Al-Oda developed the PhageScan mobile app.
