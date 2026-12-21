# Task 3 Demo — Object Detection Setup & YOLO Baseline (Faizan)

**Project:** AI-Based Traffic Rules Violation Detection System · ML Lab, BS AI, Iqra University

## What Task 3 is

My task is the object-detection foundation of the system (PRD FR-03):
a YOLO model that detects vehicles, riders and traffic lights in a frame
and hands bounding boxes to the tracking (Task 4) and plate-OCR (Task 6)
modules. Video input, ByteTrack/rules, night enhancement/RF-SVM, OCR and
the evidence logger are my teammates' tasks, not part of this module.

## Dataset: BDD100K, split into two places

- **Train place:** official BDD100K train split — **70,000 images**
- **Test place:** official BDD100K val split — **10,000 images**, held
  out for metrics (official test labels were withheld in the original
  release, so val is the test set here)
- Note: some write-ups say 69,863 train images — that is the old 2018
  single-file label release. The per-image labels used here cover all
  70,000 train images, so our counted train size is 70,000.
- **10 classes:** person, rider, car, truck, bus, train, motor, bike,
  traffic light, traffic sign
- Labels converted from BDD100K JSON `box2d` to YOLO txt format by
  `scripts/prepare_bdd100k.py`; lane/drivable-area polygons dropped.
- **No helmet class in BDD100K.** Helmet will be annotated later if
  needed (team decision).

## Baseline model

**YOLO11n** (nano) — lightweight variant per PRD (near real-time target,
limited GPU). Configurable to YOLO11s/YOLOv8n from the CLI.

The subset smoke-training script writes its model copy to
`outputs/models/bdd100k_subset_baseline/best.pt`. Model weights are not
included in the repository by default.

## Baseline result (actual, measured)

Subset baseline smoke training on CPU tonight, to prove the full
pipeline end to end: 2,000 train images + 500 test images (seed 42),
3 epochs, imgsz 416, batch 8.

| Metric (500 test images) | Value |
|---|---|
| Precision | 0.527 |
| Recall | 0.199 |
| F1 | 0.289 |
| mAP@0.5 | 0.185 |
| mAP@0.5:0.95 | 0.105 |

Sample annotated predictions: `outputs/predictions/bdd100k_subset_baseline/`.
Full metrics JSON: `outputs/evaluation/bdd100k_subset_baseline/metrics.json`.

## Honest limits

- This is a **subset baseline**, not full 70,000-image training.
  Full training script/notebook for Colab/Kaggle GPU is included
  (`notebooks/bdd100k_full_training.ipynb`: 50 epochs, imgsz 640, batch 16).
- Helmet is not in BDD100K; it needs separate annotation later.
- `train` class (rail vehicle) is extremely rare in BDD100K, so its
  per-class score is unreliable.

## Commands to run / show

```bash
pip install -r requirements.txt
python -m scripts.prepare_bdd100k --output datasets/bdd100k
python -m scripts.check_dataset --data datasets/bdd100k/data.yaml
python -m scripts.create_baseline_subset --dataset datasets/bdd100k
python -m scripts.train_subset_baseline --data datasets/bdd100k_subset/data.yaml
python -m scripts.predict --weights path/to/best.pt --source path/to/image.jpg
python -m unittest discover -s tests -v                    # 30 tests
```

## Likely questions from sir

1. **Why YOLO11n?** Lightweight and fast (PRD: near real-time, limited
   GPU). Bigger variants can be compared later with the same code
   (`--model yolo11s.pt`) using mAP + FPS.
2. **Why is val used as test?** Official BDD100K test labels were
   withheld, so the labelled val split (10,000) is our held-out test set.
3. **Where is helmet?** BDD100K has no helmet class. Baseline covers
   vehicles/rider/traffic light now; helmet annotation is planned later
   with the dataset task.
4. **Why only subset training?** CPU limit tonight. The pipeline is
   proven; full 70k training runs on Colab/Kaggle GPU with the included
   notebook (same code, same split).
5. **How do teammates use your model?** `YOLODetector.detect(frame)`
   returns class, confidence and xyxy boxes per object — Task 4 tracks
   them, Task 6 crops plates from vehicle boxes.
