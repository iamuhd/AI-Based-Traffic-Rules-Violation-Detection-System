"""Check a YOLO dataset before training (Task 3).

Examples:
    python -m scripts.check_dataset --dataset dataset1
    python -m scripts.check_dataset --dataset dataset2
    python -m scripts.check_dataset --data path/to/data.yaml
    python -m scripts.check_dataset --root path/to/dataset --write-yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from task3_yolo.config import resolve_dataset_root
from task3_yolo.dataset_check import check_dataset, generate_data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a YOLO-format dataset (Task 3 setup check)."
    )
    parser.add_argument(
        "--dataset",
        choices=["dataset1", "dataset2"],
        default="dataset1",
        help="Which placeholder dataset folder to check (default: dataset1).",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Explicit dataset folder (overrides --dataset).",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Explicit path to a data.yaml file.",
    )
    parser.add_argument(
        "--write-yaml",
        action="store_true",
        help="Generate data.yaml in the dataset folder from its layout + "
        "classes.txt, if no data.yaml exists yet.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        root = resolve_dataset_root(args.dataset, args.root)
        if args.write_yaml and not args.data:
            if not (root / "data.yaml").exists():
                written = generate_data_yaml(root)
                print(f"Wrote {written}")
        report = check_dataset(
            root=None if args.data else root,
            data_yaml=args.data,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Cannot check dataset: {exc}")
        return 2
    print(report.summary())
    return 0 if report.ok else 2


if __name__ == "__main__":
    sys.exit(main())
