"""Run the YOLO baseline on an image or a folder of images (Task 3).

Saves annotated images plus detections.json (boxes, confidence, timing/FPS).
Video/webcam capture is Task 1; this script is for baseline image testing.

Examples:
    python -m scripts.predict --source path/to/image.jpg
    python -m scripts.predict --weights runs/train/dataset1_baseline/weights/best.pt \
        --source path/to/images_folder --conf 0.35
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from task3_yolo.config import (
    DEFAULT_MODEL,
    PRETRAINED_COCO_MODELS,
    PROJECT_ROOT,
)
from task3_yolo.dataset_check import IMAGE_EXTENSIONS
from task3_yolo.detector import YOLODetector, draw_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict with the Task 3 YOLO baseline on image(s)."
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_MODEL,
        help=f"Weights file (default: {DEFAULT_MODEL}, pretrained COCO - "
        "NOT the custom traffic model; use best.pt after training).",
    )
    parser.add_argument("--source", required=True,
                        help="Image file or folder of images.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None,
                        help="e.g. 0 for first GPU, cpu for CPU. Default: auto.")
    parser.add_argument(
        "--save-dir",
        default=str(PROJECT_ROOT / "outputs" / "predictions"),
        help="Where annotated images + detections.json are saved.",
    )
    return parser.parse_args()


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(
            path for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return []


def main() -> int:
    args = parse_args()
    source = Path(args.source)
    if not source.exists():
        print(f"Source not found: {source}")
        return 2
    images = collect_images(source)
    if not images:
        print(f"No images found at: {source}")
        return 2
    if Path(args.weights).name in PRETRAINED_COCO_MODELS:
        print(
            f"NOTE: {args.weights} is the pretrained COCO model, not the "
            "custom traffic model. Its classes are COCO classes until you "
            "train on the project dataset and use best.pt."
        )
    try:
        import cv2
    except ImportError:
        print(
            "OpenCV is not installed. Run: pip install -r requirements.txt"
        )
        return 3
    try:
        detector = YOLODetector(
            weights=args.weights,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
        )
    except RuntimeError as exc:
        print(str(exc))
        return 3

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    records = []
    total_seconds = 0.0
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue
        start = time.perf_counter()
        detections = detector.detect(image)
        elapsed = time.perf_counter() - start
        total_seconds += elapsed
        annotated = draw_detections(image, detections)
        output_path = save_dir / image_path.name
        cv2.imwrite(str(output_path), annotated)
        records.append(
            {
                "image": str(image_path),
                "annotated_image": str(output_path),
                "seconds": round(elapsed, 4),
                "detections": [d.to_dict() for d in detections],
            }
        )
        print(
            f"{image_path.name}: {len(detections)} detection(s) "
            f"in {elapsed * 1000:.1f} ms"
        )

    fps = len(records) / total_seconds if total_seconds > 0 else 0.0
    summary = {
        "weights": args.weights,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "images": len(records),
        "total_detection_seconds": round(total_seconds, 4),
        "fps": round(fps, 2),
        "results": records,
    }
    json_path = save_dir / "detections.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nProcessed {len(records)} image(s), average {fps:.2f} FPS "
          "(detection time only).")
    print(f"Annotated images + {json_path} saved in {save_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
