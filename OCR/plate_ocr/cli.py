"""Command-line entry point for the plate OCR demo."""

import argparse

from .config import DEFAULT_VEHICLE_MODEL, VEHICLE_CLASSES
from .video import run_video


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run vehicle plate OCR on a video")
    parser.add_argument("--video", required=True, help="Video path or webcam index")
    parser.add_argument("--plate-model", required=True, help="YOLO plate model path")
    parser.add_argument("--vehicle-model", default=str(DEFAULT_VEHICLE_MODEL))
    parser.add_argument(
        "--vehicle-classes",
        nargs="+",
        type=int,
        default=list(VEHICLE_CLASSES),
        help="Class IDs for the selected vehicle model (default: BDD100K vehicle classes)",
    )
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--every", type=int, default=3, help="Process every Nth frame")
    parser.add_argument("--cpu", action="store_true", help="Disable EasyOCR GPU mode")
    args = parser.parse_args(argv)

    csv_path = run_video(
        args.video,
        args.plate_model,
        out_dir=args.out_dir,
        every=args.every,
        gpu=not args.cpu,
        vehicle_model=args.vehicle_model,
        vehicle_classes=args.vehicle_classes,
    )
    print(f"Saved plate records to {csv_path}")


if __name__ == "__main__":
    main()
