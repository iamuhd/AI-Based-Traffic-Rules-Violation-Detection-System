"""Baseline validation metrics for the trained YOLO model (Task 3).

Reports Precision, Recall, F1, mAP@0.5 and mAP@0.5:0.95 (PRD metrics) and
saves them to outputs/. This is the Task 3 baseline measurement only; the
final evaluation report and evidence logger are Task 7.

Example:
    python -m scripts.evaluate_model --weights runs/train/dataset1_baseline/weights/best.pt \
        --dataset dataset1 --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from task3_yolo.config import PROJECT_ROOT, resolve_dataset_root
from task3_yolo.dataset_check import check_dataset, ensure_data_yaml

DEFAULT_WEIGHTS = "runs/train/dataset1_baseline/weights/best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Task 3 YOLO baseline and save metrics."
    )
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS,
                        help=f"Trained weights (default: {DEFAULT_WEIGHTS}).")
    parser.add_argument("--dataset", choices=["dataset1", "dataset2"],
                        default="dataset1")
    parser.add_argument("--root", default=None,
                        help="Explicit dataset folder (overrides --dataset).")
    parser.add_argument("--data", default=None,
                        help="Explicit path to a data.yaml file.")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="Split to evaluate on (default: val).")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None,
                        help="e.g. 0 for first GPU, cpu for CPU. Default: auto.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output folder (default: outputs/evaluation/<dataset>_<split>).",
    )
    return parser.parse_args()


def extract_metrics(results) -> dict[str, float | None]:
    """Pull P/R/mAP out of an Ultralytics validation result, defensively."""
    metrics: dict[str, float | None] = {
        "precision": None,
        "recall": None,
        "f1": None,
        "map50": None,
        "map50_95": None,
    }
    box = getattr(results, "box", None)
    if box is not None:
        metrics["precision"] = _as_float(getattr(box, "mp", None))
        metrics["recall"] = _as_float(getattr(box, "mr", None))
        metrics["map50"] = _as_float(getattr(box, "map50", None))
        metrics["map50_95"] = _as_float(getattr(box, "map", None))
    results_dict = getattr(results, "results_dict", None) or {}
    fallbacks = {
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
        "map50": "metrics/mAP50(B)",
        "map50_95": "metrics/mAP50-95(B)",
    }
    for key, dict_key in fallbacks.items():
        if metrics[key] is None and dict_key in results_dict:
            metrics[key] = _as_float(results_dict[dict_key])
    precision, recall = metrics["precision"], metrics["recall"]
    if precision is not None and recall is not None:
        denominator = precision + recall
        metrics["f1"] = (
            2 * precision * recall / denominator if denominator else 0.0
        )
    return metrics


def _as_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> int:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_file():
        print(
            f"Weights not found: {weights}\n"
            "Train first:  python -m scripts.train --dataset "
            f"{args.dataset}\n"
            "or pass --weights path/to/best.pt"
        )
        return 2
    try:
        root = resolve_dataset_root(args.dataset, args.root)
        report = check_dataset(
            root=None if args.data else root,
            data_yaml=args.data,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Cannot validate: {exc}")
        return 2
    print(report.summary())
    if not report.ok:
        print("\nValidation not started: fix the dataset errors above.")
        return 2
    if args.split == "test" and "test" not in report.splits:
        print(
            "\nThis dataset has no test split. Use --split val, or add a "
            "held-out test split to the dataset."
        )
        return 2
    try:
        data_yaml = (
            Path(args.data)
            if args.data
            else ensure_data_yaml(root, args.dataset)
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Cannot validate: {exc}")
        return 2
    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "Ultralytics is not installed. Run: "
            "pip install -r requirements.txt"
        )
        return 3

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else PROJECT_ROOT / "outputs" / "evaluation"
        / f"{args.dataset}_{args.split}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    val_kwargs = {
        "data": str(data_yaml),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(out_dir.parent),
        "name": out_dir.name,
        "exist_ok": True,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device
    results = model.val(**val_kwargs)
    metrics = extract_metrics(results)

    record = {
        "weights": str(weights),
        "dataset": args.dataset,
        "data_yaml": str(data_yaml),
        "split": args.split,
        "imgsz": args.imgsz,
        "class_names": report.class_names,
        **metrics,
    }
    json_path = out_dir / "metrics.json"
    csv_path = out_dir / "metrics.csv"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key in ("precision", "recall", "f1", "map50", "map50_95"):
            writer.writerow([key, metrics[key]])

    print(f"\nBaseline metrics on {args.split} split:")
    for key in ("precision", "recall", "f1", "map50", "map50_95"):
        value = metrics[key]
        print(f"  {key:<10}: {value:.4f}" if value is not None
              else f"  {key:<10}: n/a")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
