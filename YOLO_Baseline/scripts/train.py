"""Train the YOLO baseline (Task 3).

The dataset is checked first; training stops cleanly (no traceback) if the
dataset is still the empty placeholder or its labels are invalid.

Examples:
    python -m scripts.train --dataset dataset1
    python -m scripts.train --dataset dataset1 --model yolo11s.pt --epochs 80
    python -m scripts.train --data path/to/data.yaml --device 0
    python -m scripts.train --dataset dataset2  # later, once dataset2 exists
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from task3_yolo.config import DEFAULT_MODEL, resolve_dataset_root
from task3_yolo.dataset_check import check_dataset, ensure_data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Task 3 YOLO baseline model."
    )
    parser.add_argument(
        "--dataset",
        choices=["dataset1", "dataset2"],
        default="dataset1",
        help="Dataset folder to train on (default: dataset1).",
    )
    parser.add_argument("--root", default=None,
                        help="Explicit dataset folder (overrides --dataset).")
    parser.add_argument("--data", default=None,
                        help="Explicit path to a data.yaml file.")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Base model to fine-tune (default: {DEFAULT_MODEL}).")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None,
                        help="e.g. 0 for first GPU, cpu for CPU. Default: auto.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default=None,
                        help="Run name under runs/train/ "
                        "(default: <dataset>_baseline).")
    parser.add_argument("--resume", action="store_true",
                        help="Resume the named run instead of starting fresh.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        root = resolve_dataset_root(args.dataset, args.root)
        report = check_dataset(
            root=None if args.data else root,
            data_yaml=args.data,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Cannot start training: {exc}")
        return 2

    print(report.summary())
    if not report.ok:
        print(
            "\nTraining not started. Add/fix the dataset first, then run: "
            f"python -m scripts.check_dataset --dataset {args.dataset}"
        )
        return 2

    try:
        data_yaml = (
            Path(args.data)
            if args.data
            else ensure_data_yaml(root, args.dataset)
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Cannot start training: {exc}")
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "Ultralytics is not installed. Run: "
            "pip install -r requirements.txt"
        )
        return 3

    run_name = args.name or f"{args.dataset}_baseline"
    print(f"\nTraining {args.model} on {data_yaml}")
    print(f"Epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} "
          f"seed={args.seed}")
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "project": "runs/train",
        "name": run_name,
        "resume": args.resume,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device
    model.train(**train_kwargs)

    best = Path("runs/train") / run_name / "weights" / "best.pt"
    print(f"\nDone. Best weights: {best}")
    print(
        "Next: python -m scripts.evaluate_model "
        f"--weights {best} --dataset {args.dataset} --split test"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
