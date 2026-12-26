# Car Detector

A small, end-to-end car detector built with classic computer vision on the Kaggle [Car Object Detection](https://www.kaggle.com/datasets/sshikamaru/car-object-detection) dataset. No neural network: it describes image windows with HOG features, classifies them with a linear model, scans the photo with a sliding window over an image pyramid, and exposes a validated `ObjectDetector` class that returns a box for each car.

## Features

- **Careful data cleaning**: drops rows with missing or non-numeric coordinates, boxes thinner than 4 px or upside down, and rows pointing to missing images.
- **Leak-free split by photo**: photos (not crops) are split 70/15/15 into train / validation / test, so no photo is seen in more than one part.
- **HOG features**: a 96 x 48 px window (12 x 6 cells of 8 px, 9 orientations) becomes 1,980 numbers describing edge directions, ignoring colour and brightness.
- **Training windows**: car crops and their mirror images as positives, random non-car windows at realistic sizes as negatives, plus **hard negatives** (the model's own false alarms) mined from the training photos.
- **Four candidate models**, compared as detectors on the validation photos:
  | Model | Notes |
  |---|---|
  | Linear SVM | `C=0.01` |
  | Linear SVM | `C=0.1` |
  | Linear SVM | `C=1` |
  | Logistic Regression | `C=1` |
- **Fast scanning**: HOG is computed once per pyramid level and every window is a slice of it; non-maximum suppression keeps one box per car.
- **Detector metrics**: average precision at IoU 0.5, plus precision, recall, F1 and mean IoU at the chosen threshold.
- **Safe inference API** accepting a path, bytes, a PIL image or a uint8 array, with input validation and a configurable threshold.

## Project structure

```
.
├── src/objectdetector/
│   ├── __init__.py               # exports ObjectDetector
│   ├── data.py                   # load_raw, clean, load_dataset, split_images, load_image
│   ├── model.py                  # HOG features, sliding-window scan, IoU, NMS, build_candidates
│   ├── train.py                  # train(): sampling, hard negatives, evaluation, model selection, saving
│   └── detector.py               # ObjectDetector: load, detect, annotate
├── data/raw/                     # Kaggle dataset (not included)
├── models/                       # created by training: model.joblib, metrics.json
├── demo.ipynb                    # notebook demo of every function
```

## Setup

pip3 install -r requirements.txt

Download the dataset from the [Kaggle dataset page](https://www.kaggle.com/datasets/sshikamaru/car-object-detection) and unzip it into `data/raw/`, so the photos are in `data/raw/data/training_images/` and the CSV is `data/raw/data/train_solution_bounding_boxes (1).csv` (see `data/raw/README.md`).

## Train

```python
from objectdetector.train import train

train(
    csv_path="data/raw/data/train_solution_bounding_boxes (1).csv",
    images_dir="data/raw/data/training_images",
    out_dir="models",
    model_file_name="model.joblib",
    metrics_file_name="metrics.json",
    seed=42,
    quick=False,       # True tries one candidate only
    max_images=None,   # use fewer photos for a fast test run
)
```

This writes the trained model bundle to `models/model.joblib` and the validation and test metrics to `models/metrics.json`. Scanning many photos for each candidate takes some minutes.

## Detect

```python
from objectdetector import ObjectDetector

od = ObjectDetector.load("models/model.joblib")

od.detect("street.jpg")
# {'image': {'width': 676, 'height': 380}, 'threshold': 0.31,
#  'detections': [{'label': 'car', 'score': 0.78, 'box': {'x1': 207.4, 'y1': 322.6, 'x2': 299.5, 'y2': 368.6}}]}

png_bytes = od.annotate("street.jpg")
```

Boxes are in pixels of the original picture, top-left origin, best score first. `score` is the classifier's margin: bigger means surer, but it is not a probability. `detect(image, threshold=..., max_detections=...)` overrides the saved threshold and the number of boxes. Inputs are validated: empty or unreadable images, files over 15 MB, pictures over 25 million pixels and unsupported types raise a `ValueError`. Pictures wider or taller than 1280 px are scanned at a reduced size and the boxes are mapped back.

## How it works

1. **Clean**: drop bad rows and missing images, group the boxes by photo.
2. **Split**: photos are split 70/15/15 into train / validation / test.
3. **Sample**: car crops and mirrors as positives, random windows overlapping no car (IoU < 0.1) as negatives.
4. **Fit and mine**: fit each candidate, scan training photos for false alarms, add them as negatives and fit again.
5. **Select**: scan the validation photos (image pyramid in 20% steps, sliding window, NMS) and keep the candidate with the best average precision; the threshold is the best-F1 point on the validation photos.
6. **Evaluate**: score once on the test photos.
7. **Ship**: retrain the winner on all annotated photos and save it together with its HOG settings, scan settings, threshold and metrics.

## Notes

- One window shape: cars seen from the front or at an angle, occluded cars and very small cars are often missed.
- The dataset looks like frames from videos, so a random split can put near-identical frames in different parts and the test score is likely optimistic.
- A pretrained YOLO or Faster R-CNN would be far more accurate; this project is about understanding the pieces.
- Models are saved with `joblib` (pickle). Only load model files you trust, and load them with the same scikit-learn version used for training.

## Dataset

[Car Object Detection](https://www.kaggle.com/datasets/sshikamaru/car-object-detection) (Kaggle, author: sshikamaru): street photos (676 x 380) with one CSV row per labelled car box. Check the dataset page for its license before publishing the model or the images.
