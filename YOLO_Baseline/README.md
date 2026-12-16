# Task 3 — Object Detection Setup & YOLO Baseline

**Owner: Faizan (Task 3 only)** · AI-Based Traffic Rules Violation Detection
System · ML Lab, BS AI, Iqra University

This module sets up Ultralytics YOLO object detection (PRD FR-03: vehicles,
riders, helmets, traffic lights), trains a lightweight baseline, measures
baseline metrics (Precision, Recall, F1, mAP@0.5) and FPS, and exposes a
simple detector API for teammates.

**Not included** (teammates' tasks): video I/O & repo architecture (Task 1,
Umair), dataset curation/annotation (Task 2, Taha), ByteTrack & violation
rules (Task 4, Akash), nighttime enhancement & RF/SVM (Task 5, Shahvier),
number-plate cropping & OCR (Task 6, Awais), evidence logger / final
evaluation / literature review (Task 7, Huzzy).

> **Status:** BDD100K baseline done. Split into two places (train
> 70,000 / test 10,000), subset baseline trained on CPU (2,000 train +
> 500 test, seed 42, 3 epochs, imgsz 416), model file
> `outputs/bdd100k_baseline_best.pt`, metrics in
> `outputs/baseline_metrics.json`, demo summary in `DEMO_FOR_SIR.md`.
> Full 70,000-image training runs on GPU via
> `BDD100K_full_training.ipynb`. `yolo11n.pt` pretrained weights are
> COCO weights, **not** the custom traffic model.

## Baseline model choice

Default: **YOLO11n** (nano) — the lightweight variant the PRD asks for
(near real-time target, limited GPU, Colab/Kaggle training). It is fully
configurable: `--model yolo11s.pt` for more accuracy, or `--model
yolov8n.pt` if the team settles on YOLOv8. Compare them later using
`validate.py` metrics + FPS from `predict.py`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / Mac
pip install -r requirements.txt
```

## Kaggle API setup (dataset download ke liye)

Ek manual step sirf tum kar sakte ho: kaggle.com par login →
profile picture → **Settings → API → Create New Token**.
`kaggle.json` file download ho jayegi. Phir bas ye chalao:

```bash
python setup_kaggle_api.py            # token khud dhoondh kar set + API test
python setup_kaggle_api.py --download # BDD100K (YOLO format) bhi download
```

Script `kaggle.json` ko Downloads folder / current folder se khud
dhoondh kar `~/.kaggle/kaggle.json` mein rakh deti hai aur API test
kar leti hai. Default dataset: `ahmedsa321/bd100k-yolo-conveted`
(`--dataset owner/name` se badal sakte ho, `--path` se folder).
`kaggle.json` password jaisi hai — kisi ko mat bhejna, chat mein
mat dalna, GitHub par mat charhana (`.gitignore` mein already hai).

## BDD100K dataset (current baseline)

```bash
python prepare_bdd100k.py --output datasets/bdd100k
python check_dataset.py --data datasets/bdd100k/data.yaml
```

This downloads BDD100K and splits it into exactly two places:

- `datasets/bdd100k/train/` — official train split, 70,000 images
- `datasets/bdd100k/test/` — official val split, 10,000 images, held
  out as the test set (official test labels were withheld originally)

10 classes: person, rider, car, truck, bus, train, motor, bike,
traffic light, traffic sign. **No helmet class** in BDD100K — helmet
will be annotated later if needed. See `datasets/bdd100k/README_SPLIT.md`
after running prepare, and `DEMO_FOR_SIR.md` for the demo summary.

CPU baseline subset + training:

```bash
python make_baseline_subset.py --dataset datasets/bdd100k
python train_baseline.py --data datasets/bdd100k_subset/data.yaml
```

Full training on GPU: `BDD100K_full_training.ipynb` (Colab/Kaggle,
50 epochs, imgsz 640, batch 16).

## Other dataset folders (placeholders)

- `datasets/dataset1/` — reserved
- `datasets/dataset2/` — reserved place for a second dataset (later)

Each dataset must be in YOLO format, either layout:

```text
Layout A                     Layout B (Roboflow export)
dataset1/                    dataset1/
  data.yaml                    data.yaml
  images/train|val|test/       train|valid|test/images/
  labels/train|val|test/       train|valid|test/labels/
```

Label line format: `class_id x_center y_center width height`
(coordinates normalised to 0–1). Class names come from the dataset's own
`data.yaml` (`names:`) or `classes.txt`, in exact label-id order — the code
never guesses them. See `configs/dataset1.yaml.example` /
`configs/dataset2.yaml.example` (example classes only, to confirm against
the real annotation).

## Commands

```bash
# 1. Check a dataset before training (counts, label errors, class balance)
python check_dataset.py --dataset dataset1
python check_dataset.py --dataset dataset2
python check_dataset.py --data path/to/data.yaml

# 2. Train the baseline (dataset is checked first; stops cleanly if missing)
python train.py --dataset dataset1
python train.py --dataset dataset1 --model yolo11s.pt --epochs 80 --batch 16
python train.py --dataset dataset2            # later, when dataset2 exists

# 3. Baseline metrics on val / held-out test (saved to outputs/)
python validate.py --weights runs/train/dataset1_baseline/weights/best.pt --dataset dataset1 --split val
python validate.py --weights runs/train/dataset1_baseline/weights/best.pt --dataset dataset1 --split test

# 4. Predict on an image or folder (annotated images + detections.json + FPS)
python predict.py --weights runs/train/dataset1_baseline/weights/best.pt --source path/to/images
python predict.py --source path/to/image.jpg   # pretrained COCO demo only
```

On Colab/Kaggle: upload this folder + the dataset, run the same commands
(`--device 0` for GPU). Training output: `runs/train/<name>/weights/best.pt`.

## Detector API for teammates

```python
from task3_yolo import YOLODetector

detector = YOLODetector("runs/train/dataset1_baseline/weights/best.pt",
                        conf=0.25, iou=0.45, imgsz=640)
detections = detector.detect(frame)   # numpy frame (Task 1) or image path
for d in detections:                  # hand these to tracking (Task 4) /
    print(d.class_name,               # plate cropping (Task 6)
          d.confidence, d.xyxy, d.center)
```

Each `Detection` has `class_id`, `class_name`, `confidence`, `xyxy`
(x_min, y_min, x_max, y_max in pixels), `center`, `width`, `height`, and
`to_dict()` for JSON/logging by teammates.

## Tests (no dataset / no GPU needed)

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
setup_kaggle_api.py Kaggle API token setup + dataset download CLI
check_dataset.py   dataset validation CLI
train.py           training CLI (checks dataset first)
validate.py        baseline metrics CLI -> outputs/metrics_*.json/.csv
predict.py         image/folder prediction CLI -> outputs/predictions/
task3_yolo/
  config.py        paths, default model/settings (dataset1/dataset2)
  dataset_check.py YOLO layout/label validation, data.yaml generation
  detector.py      YOLODetector + Detection (teammate API)
configs/           dataset1/dataset2 example YAMLs (placeholders)
datasets/          dataset1/ and dataset2/ placeholder folders
tests/             unit tests (synthetic data, fake boxes)
```
