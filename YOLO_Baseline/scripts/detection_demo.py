"""Run the trained detector on an image or every image in a demo folder."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from task3_yolo.config import PROJECT_ROOT
from task3_yolo.dataset_check import IMAGE_EXTENSIONS
from task3_yolo.detector import YOLODetector, draw_detections


def select_input_images(input_path: Path) -> list[Path]:
    """Return one supported image or every supported image in a folder."""
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input image or folder not found: {input_path}")

    images = sorted(
        (
            path for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: (path.name.casefold(), path.name),
    )
    if not images:
        raise ValueError(f"No supported images found in {input_path}.")
    return images


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the trained YOLO detector on one image or every supported "
            "image in a folder."
        )
    )
    parser.add_argument(
        "--weights",
        default=str(PROJECT_ROOT / "bdd100k_full" / "best.pt"),
        help="Trained YOLO checkpoint.",
    )
    parser.add_argument(
        "--input-dir",
        default=str(PROJECT_ROOT / "integration" / "input" / "images"),
        help=(
            "One image or folder containing images "
            "(default: integration input folder)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "integration" / "output"),
        help="Folder where detections.json and annotated images are written.",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device",
        default=None,
        help="e.g. 0 for GPU or cpu. Default: Ultralytics auto-selection.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    weights = Path(args.weights).expanduser()
    input_path = Path(args.input_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()

    try:
        images = select_input_images(input_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Cannot start demo: {exc}")
        return 2

    if not weights.is_file():
        print(f"Model checkpoint not found: {weights}")
        return 2

    try:
        import cv2
    except ImportError:
        print("OpenCV is not installed. Run: pip install -r requirements.txt")
        return 3

    try:
        detector = YOLODetector(
            weights=weights,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
        )
    except RuntimeError as exc:
        print(str(exc))
        return 3

    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    records = []
    total_seconds = 0.0

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read input image: {image_path}")

        start = time.perf_counter()
        detections = detector.detect(image)
        elapsed = time.perf_counter() - start
        total_seconds += elapsed

        output_path = annotated_dir / image_path.name
        written = cv2.imwrite(
            str(output_path), draw_detections(image, detections)
        )
        if not written:
            raise OSError(f"Could not write annotated image: {output_path}")

        records.append(
            {
                "source_image": str(image_path.resolve()),
                "annotated_image": str(output_path.relative_to(output_dir)),
                "inference_seconds": round(elapsed, 4),
                "detections": [item.to_dict() for item in detections],
            }
        )
        print(f"{image_path.name}: {len(detections)} detection(s)")

    fps = len(records) / total_seconds if total_seconds else 0.0
    names = detector.class_names
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "weights": weights.name,
        "weights_sha256": sha256_file(weights),
        "class_names": names,
        "confidence_threshold": args.conf,
        "iou_threshold": args.iou,
        "image_size": args.imgsz,
        "image_count": len(records),
        "average_inference_fps": round(fps, 2),
        "results": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    detections_path = output_dir / "detections.json"
    detections_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Processed {len(records)} images.")
    print(f"Annotated images: {annotated_dir}")
    print(f"Detection output: {detections_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
