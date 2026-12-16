"""Task 3: Object Detection Setup & YOLO Baseline (Faizan).

Exports the detector API teammates can import:
    from task3_yolo import YOLODetector, Detection
"""

from .config import DEFAULT_MODEL, PROJECT_ROOT, YOLOSettings
from .detector import Detection, YOLODetector

__all__ = [
    "DEFAULT_MODEL",
    "PROJECT_ROOT",
    "YOLOSettings",
    "Detection",
    "YOLODetector",
]
