"""Video tracking, plate OCR, and local evidence export."""

import csv
import math
from pathlib import Path

from .config import DEFAULT_VEHICLE_MODEL, VEHICLE_CLASSES
from .pipeline import PlatePipeline
from .voting import PlateVoter


def run_video(
    video,
    plate_model,
    out_dir="output",
    every=3,
    gpu=True,
    vehicle_model=DEFAULT_VEHICLE_MODEL,
    vehicle_classes=VEHICLE_CLASSES,
):
    """Read sampled vehicle plates and write CSV plus the best crop per track."""
    if every < 1:
        raise ValueError("every must be at least 1")

    import cv2
    from ultralytics import YOLO

    output = Path(out_dir)
    plates_dir = output / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    vehicles = YOLO(vehicle_model)
    pipeline = PlatePipeline(plate_model, gpu=gpu)
    voter = PlateVoter(min_conf=pipeline.min_conf)

    source = int(video) if str(video).isdigit() else str(video)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Cannot open video: {video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_number = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1
            result = vehicles.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=list(vehicle_classes),
                verbose=False,
            )[0]
            if frame_number % every or result.boxes.id is None:
                continue
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if not math.isfinite(timestamp_ms) or (
                frame_number > 1 and timestamp_ms <= 0
            ):
                timestamp_ms = (
                    (frame_number - 1) * 1000.0 / fps
                    if math.isfinite(fps) and fps > 0
                    else None
                )
            for box, track_id in zip(
                result.boxes.xyxy.tolist(), result.boxes.id.int().tolist()
            ):
                voter.add(
                    track_id,
                    pipeline.read_plate(
                        frame,
                        box,
                        frame_number=frame_number,
                        timestamp_ms=timestamp_ms,
                    ),
                )
    finally:
        capture.release()

    csv_path = output / "plates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "vehicle_id",
                "plate_text",
                "confidence",
                "detector_confidence",
                "uncertain",
                "uncertainty_reasons",
                "frame_number",
                "timestamp_ms",
                "crop",
            ]
        )
        for track_id in sorted(voter.votes):
            read = voter.result_details(track_id)
            crop_path = plates_dir / f"vehicle_{track_id}.jpg"
            if not cv2.imwrite(str(crop_path), read.crop):
                raise OSError(f"Could not save plate crop: {crop_path}")
            writer.writerow(
                [
                    track_id,
                    read.text,
                    f"{read.confidence:.4f}",
                    f"{read.detector_confidence:.4f}",
                    read.uncertain,
                    ";".join(read.uncertainty_reasons),
                    read.frame_number,
                    read.timestamp_ms,
                    str(crop_path),
                ]
            )
    return csv_path
