"""YOLO detector wrapper for Task 3.

Teammate interface (no other task is implemented here):
    detector = YOLODetector("runs/train/dataset1_baseline/weights/best.pt")
    detections = detector.detect(frame)   # frame: numpy array from Task 1
    for d in detections:                  # -> Task 4 tracking / Task 6 OCR
        print(d.class_name, d.confidence, d.xyxy, d.center)

Ultralytics and OpenCV are imported lazily, so importing this module (and
running the unit tests / dataset checker) works before they are installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import DEFAULT_MODEL


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max (pixels)

    @property
    def center(self) -> tuple[float, float]:
        x_min, y_min, x_max, y_max = self.xyxy
        return ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)

    @property
    def width(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def height(self) -> float:
        return self.xyxy[3] - self.xyxy[1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "xyxy": [round(float(value), 2) for value in self.xyxy],
            "center": [round(float(value), 2) for value in self.center],
            "width": round(float(self.width), 2),
            "height": round(float(self.height), 2),
        }


def _as_list(value: Any) -> list:
    """Convert a tensor / array / scalar-ish value to a plain list."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        result = value.tolist()
        return result if isinstance(result, list) else [result]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _name_for(class_id: int, names: Any) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def parse_result(result: Any, class_names: Any = None) -> list[Detection]:
    """Parse one Ultralytics result into Detection objects.

    Written against plain attributes/lists so it is unit-testable with fake
    box objects and without ultralytics installed.
    """
    names = class_names if class_names is not None else getattr(
        result, "names", None
    )
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    detections: list[Detection] = []

    # Normal Ultralytics shape: boxes.xyxy / boxes.conf / boxes.cls arrays.
    if hasattr(boxes, "xyxy"):
        xyxy_rows = _as_list(boxes.xyxy)
        confidences = _as_list(getattr(boxes, "conf", []))
        class_ids = _as_list(getattr(boxes, "cls", []))
        for index, row in enumerate(xyxy_rows):
            coords = [float(value) for value in _as_list(row)[:4]]
            if len(coords) != 4:
                continue
            class_id = int(class_ids[index]) if index < len(class_ids) else -1
            confidence = (
                float(confidences[index]) if index < len(confidences) else 0.0
            )
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=_name_for(class_id, names),
                    confidence=confidence,
                    xyxy=(coords[0], coords[1], coords[2], coords[3]),
                )
            )
        return detections

    # Fallback: an iterable of individual box objects.
    if isinstance(boxes, Iterable):
        for box in boxes:
            coords = [float(value) for value in _as_list(
                getattr(box, "xyxy", [])
            )[:4]]
            # A single box may come back as [[x1, y1, x2, y2]].
            if len(coords) == 1 and isinstance(
                getattr(box, "xyxy", None), (list, tuple)
            ):
                inner = _as_list(box.xyxy)
                if inner and isinstance(inner[0], (list, tuple)):
                    coords = [float(value) for value in inner[0][:4]]
            if len(coords) != 4:
                continue
            class_values = _as_list(getattr(box, "cls", []))
            conf_values = _as_list(getattr(box, "conf", []))
            class_id = int(class_values[0]) if class_values else -1
            confidence = float(conf_values[0]) if conf_values else 0.0
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=_name_for(class_id, names),
                    confidence=confidence,
                    xyxy=(coords[0], coords[1], coords[2], coords[3]),
                )
            )
    return detections


class YOLODetector:
    """Thin, testable wrapper around an Ultralytics YOLO model."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_MODEL,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str | None = None,
        class_filter: Sequence[int] | None = None,
        model: Any = None,
    ) -> None:
        self.weights = str(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.class_filter = (
            list(class_filter) if class_filter is not None else None
        )
        if model is not None:
            self._model = model
        else:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Ultralytics is not installed. Run: "
                    "pip install -r requirements.txt"
                ) from exc
            self._model = YOLO(self.weights)

    @property
    def class_names(self) -> Any:
        return getattr(self._model, "names", None)

    def detect(self, source: Any) -> list[Detection]:
        """Detect objects in an image path or a single numpy frame.

        A frame is simply handed to the model; capturing video/webcam input
        is Task 1, tracking the returned boxes is Task 4.
        """
        kwargs: dict[str, Any] = {
            "source": source,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        if self.class_filter is not None:
            kwargs["classes"] = self.class_filter
        results = self._model.predict(**kwargs)
        if not results:
            return []
        return parse_result(results[0], self.class_names)

    # Explicit alias for the frame-based pipeline teammates will build.
    detect_frame = detect


def draw_detections(image: Any, detections: Sequence[Detection]) -> Any:
    """Return a copy of ``image`` with boxes + labels drawn (OpenCV)."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is not installed. Run: pip install -r requirements.txt"
        ) from exc
    annotated = image.copy()
    for detection in detections:
        x_min, y_min, x_max, y_max = (int(v) for v in detection.xyxy)
        cv2.rectangle(
            annotated, (x_min, y_min), (x_max, y_max), (0, 200, 0), 2
        )
        label = f"{detection.class_name} {detection.confidence:.2f}"
        cv2.putText(
            annotated,
            label,
            (x_min, max(y_min - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated
