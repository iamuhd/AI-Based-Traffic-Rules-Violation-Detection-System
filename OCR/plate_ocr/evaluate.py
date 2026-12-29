"""Evaluate a trained YOLO plate detector."""

from pathlib import Path


def evaluate_plate_detector(model_path, data_yaml):
    """Return precision, recall, and mAP@0.5 for a held-out dataset YAML."""
    model_path, data_yaml = Path(model_path), Path(data_yaml)
    if not model_path.is_file():
        raise FileNotFoundError(f"Plate model does not exist: {model_path}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {data_yaml}")

    from ultralytics import YOLO

    metrics = YOLO(str(model_path)).val(data=str(data_yaml))
    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
    }
