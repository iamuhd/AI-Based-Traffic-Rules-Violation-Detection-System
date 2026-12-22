# YOLO Baseline

Task 3's object-detection module for the AI-Based Traffic Rules Violation
Detection System. It provides BDD100K preparation, dataset checks, training,
evaluation, image prediction, and a detector API for integration with the
tracking and plate-recognition components.

## Project layout

```text
configs/                 Dataset configuration examples
docs/                    Demo and evaluation-artifact guidance
notebooks/               GPU training notebook
outputs/
  evaluation/            Metrics and validation reports/plots
  predictions/           Annotated prediction examples
  models/                 Locally generated subset model snapshots
integration/
  input/images/           Images passed to the detector
  output/                 detections.json and annotated images for other modules
scripts/                 Dataset and model command-line tools
task3_yolo/              Reusable detector API and dataset validation
tests/                   Unit tests
```

The in-use `bdd100k_full/` model folder is maintained separately from the
generated evaluation and prediction outputs.

## Setup

Run commands from this directory:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

## Prepare and check BDD100K

The preparation script converts BDD100K labels to YOLO format. It uses the
official train split for training and the labeled official validation split
as the held-out test split; official test labels are not available.

```bash
python -m scripts.prepare_bdd100k --output datasets/bdd100k
python -m scripts.check_dataset --data datasets/bdd100k/data.yaml
```

The Kaggle API helper is optional when using a Kaggle-hosted dataset:
`python -m scripts.setup_kaggle_api --download`. Never commit or share
`kaggle.json`; it contains credentials.

BDD100K has 10 classes: person, rider, car, truck, bus, train, motor, bike,
traffic light, and traffic sign. It does not include a helmet class.

## Training

For the deterministic CPU subset smoke run:

```bash
python -m scripts.create_baseline_subset --dataset datasets/bdd100k
python -m scripts.train_subset_baseline --data datasets/bdd100k_subset/data.yaml
```

For the full GPU training workflow, use
`notebooks/bdd100k_full_training.ipynb` on Kaggle or Colab. The notebook
trains YOLO11n for 50 epochs at 640px. The active full-training model files
are kept in `bdd100k_full/`; this directory is intentionally separate from
generated results.

For other YOLO-format datasets, use the generic CLI:

```bash
python -m scripts.check_dataset --dataset dataset1
python -m scripts.train --dataset dataset1
```

The examples in `configs/` are templates; replace their paths and class names
with values verified against the actual dataset labels.

## Evaluate and predict

Evaluate a trained model on a dataset split:

```bash
python -m scripts.evaluate_model \
  --weights runs/train/dataset1_baseline/weights/best.pt \
  --dataset dataset1 --split test
```

By default, metrics are saved under
`outputs/evaluation/<dataset>_<split>/`. For a particular checkpoint or epoch,
pass `--out-dir outputs/evaluation/<checkpoint>_epoch<NN>_<split>`.
Ultralytics plots and validation reports from `runs/detect/val` should be
stored in the same run-specific evaluation directory. See
`outputs/evaluation/README.md`.

Run predictions on an image or image directory:

```bash
python -m scripts.predict \
  --weights runs/train/dataset1_baseline/weights/best.pt \
  --source path/to/images
```

The default prediction output is under `outputs/predictions/`.

Generated `.pt` files are ignored by Git by default; the subset training
script writes its model copy to
`outputs/models/bdd100k_subset_baseline/best.pt`.

## Detection demo and module handoff

From the `YOLO_Baseline` directory:

1. Install dependencies with `pip install -r requirements.txt`.
2. Put any number of original images in `integration/input/images/`.
   Supported formats include JPG, PNG, BMP, WEBP, and TIFF. The demo
   processes every supported image in the folder, in case-insensitive
   alphabetical order. To run one image, pass its path with `--input-dir`.
3. Run the trained model:

   ```bash
   python -m scripts.detection_demo
   ```

   It uses `bdd100k_full/best.pt` by default, with confidence 0.25 and
   640px inference. Choose another checkpoint with `--weights path/to/model.pt`;
   input and output paths can also be changed with `--input-dir` and
   `--output-dir`.
4. Open `integration/output/annotated/` to present the labeled images.
   The sibling `integration/output/detections.json` contains each image's
   detections, coordinates, confidence, and checkpoint hash.

The output JSON is the folder-based handoff for future modules. Detection
records expose both the model's `class_id` and `class_name`; downstream
modules should use `class_name` and geometry rather than assuming class IDs
are consistent across different model versions. See
`integration/output/README.md` for the output contract. Input images and
generated output files are local and ignored by Git.

## Detector API

```python
from task3_yolo import YOLODetector

detector = YOLODetector("path/to/best.pt", conf=0.25, iou=0.45, imgsz=640)
detections = detector.detect(frame)  # NumPy frame or image path
for detection in detections:
    print(detection.class_name, detection.confidence, detection.xyxy)
```

`Detection` exposes `class_id`, `class_name`, `confidence`, `xyxy`, `center`,
`width`, `height`, and `to_dict()`.

## Tests

From this directory:

```bash
python -m unittest discover -s tests -v
```
