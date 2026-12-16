"""Central settings for Task 3: Object Detection Setup & YOLO Baseline.

Only Task 3 lives here. Video I/O, tracking, violation rules, nighttime
enhancement, RF/SVM, plate OCR and the evidence logger belong to teammates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Datasets arrive later. dataset1 is the one Boss will supply for train/test;
# dataset2 is a placeholder place left for the second dataset.
DATASET_PATHS: dict[str, Path] = {
    "dataset1": PROJECT_ROOT / "datasets" / "dataset1",
    "dataset2": PROJECT_ROOT / "datasets" / "dataset2",
}

# Lightweight baseline (PRD: lightweight YOLO, near real-time, limited GPU).
# YOLO11n = nano model: fastest to train/run for a baseline. Change it with
# --model on the CLI (e.g. yolo11s.pt for more accuracy, yolov8n.pt if the
# team decides on YOLOv8) without touching any other code.
DEFAULT_MODEL = "yolo11n.pt"
PRETRAINED_COCO_MODELS = {
    "yolo11n.pt", "yolo11s.pt", "yolo11m.pt",
    "yolov8n.pt", "yolov8s.pt", "yolov8m.pt",
}


@dataclass
class YOLOSettings:
    """Default training / inference settings. Every value is overridable
    from the command line; nothing here is a claim about results."""

    model: str = DEFAULT_MODEL
    imgsz: int = 640
    epochs: int = 50
    batch: int = 16
    conf: float = 0.25
    iou: float = 0.45
    device: str | None = None  # None = Ultralytics auto (GPU if available)
    seed: int = 42
    dataset_paths: dict[str, Path] = field(
        default_factory=lambda: dict(DATASET_PATHS)
    )


def resolve_dataset_root(dataset: str | None, root: str | Path | None) -> Path:
    """Return the dataset folder for --dataset / --root arguments."""
    if root:
        return Path(root).expanduser()
    name = dataset or "dataset1"
    if name not in DATASET_PATHS:
        raise ValueError(
            f"Unknown dataset '{name}'. Use dataset1, dataset2, "
            "or pass an explicit --root / --data path."
        )
    return DATASET_PATHS[name]
