"""ByteTrack vehicle tracking wrapper for Task 4 (FR-04).

Wraps Ultralytics YOLO + ByteTrack (``tracker="bytetrack.yaml"``) and maintains
a bounded rolling history of center-point trajectories per ``track_id`` for
downstream spatial rule evaluation.

Supports two integration modes with Task 3 (Object Detection):
  1. End-to-end frame mode: ``tracker.track_frame(frame)`` runs the loaded YOLO
     weights (e.g., ``yolov8n.pt`` or Task 3's custom ``best.pt``) with
     ``model.track(..., persist=True, tracker="bytetrack.yaml")``.
  2. Pre-computed detection mode: ``tracker.update_from_detections(detections)``
     accepts detections already produced by Task 3 and associates persistent
     track IDs via Ultralytics' ``BYTETracker``.
"""

from __future__ import annotations

import inspect
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)
Point2D = Tuple[float, float]

# Default COCO vehicle/rider/person IDs for yolov8n.pt / yolo11n.pt demo testing:
# 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
DEFAULT_COCO_TRAFFIC_CLASSES: Tuple[int, ...] = (0, 1, 2, 3, 5, 7)

# Default BDD100K class IDs from Task 3 (YOLO_Baseline/configs/bdd100k.yaml):
# 0: person, 1: rider, 2: car, 3: truck, 4: bus, 6: motor, 7: bike
DEFAULT_BDD100K_TRAFFIC_CLASSES: Tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7)


@dataclass(frozen=True)
class Detection:
    """Single-frame object detection input expected from Task 3.

    Compatible with both ``bbox`` and Task 3's ``xyxy`` field naming
    (``task3_yolo.detector.Detection``).
    """

    bbox: BBox
    confidence: float
    class_id: int
    class_name: str = ""

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError("class_id must be non-negative")
        if len(self.bbox) != 4 or not all(
            math.isfinite(float(value)) for value in self.bbox
        ):
            raise ValueError("bbox must contain four finite coordinates")
        x1, y1, x2, y2 = (float(value) for value in self.bbox)
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must have non-negative origin and positive area")
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be finite and between 0 and 1")

    @property
    def xyxy(self) -> BBox:
        """Alias matching Task 3 ``task3_yolo.detector.Detection.xyxy``."""
        return self.bbox

    @classmethod
    def from_any(
        cls,
        item: Union["Detection", Mapping[str, Any], Any],
        class_names: Optional[Mapping[int, str]] = None,
    ) -> "Detection":
        """Normalize a Task 3/Task 4 ``Detection`` object or dict into ``Detection``."""
        if isinstance(item, Detection):
            if not item.class_name and class_names and item.class_id in class_names:
                return Detection(
                    bbox=item.bbox,
                    confidence=item.confidence,
                    class_id=item.class_id,
                    class_name=str(class_names[item.class_id]),
                )
            return item

        if isinstance(item, Mapping):
            raw_bbox = item.get("bbox", item.get("xyxy"))
            if raw_bbox is None:
                raise KeyError("Detection dict must contain 'bbox' or 'xyxy'")
            cls_id = int(item["class_id"])
            cls_name = str(
                item.get("class_name")
                or (class_names.get(cls_id, str(cls_id)) if class_names else str(cls_id))
            )
            conf = float(item["confidence"])
        else:
            # Duck-typed Task 3 object (task3_yolo.detector.Detection uses .xyxy)
            raw_bbox = getattr(item, "bbox", None)
            if raw_bbox is None:
                raw_bbox = getattr(item, "xyxy", None)
            if raw_bbox is None:
                raise TypeError(f"Unsupported detection object: {type(item).__name__}")
            cls_id = int(getattr(item, "class_id"))
            cls_name = str(
                getattr(item, "class_name", "")
                or (class_names.get(cls_id, str(cls_id)) if class_names else str(cls_id))
            )
            conf = float(getattr(item, "confidence"))

        bbox: BBox = (
            float(raw_bbox[0]),
            float(raw_bbox[1]),
            float(raw_bbox[2]),
            float(raw_bbox[3]),
        )
        return cls(
            bbox=bbox,
            confidence=conf,
            class_id=cls_id,
            class_name=cls_name,
        )


@dataclass
class TrackedObject:
    """Tracked object output produced by ``VehicleTracker`` for ``spatial_rules``."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    center: Point2D
    trajectory: Tuple[Point2D, ...] = field(default_factory=tuple)
    last_seen_frame: int = 0
    track_age: int = 1
    direction: Optional[Point2D] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize tracked state to a plain dictionary."""
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "center": [round(float(v), 2) for v in self.center],
            "trajectory": [[round(float(px), 2), round(float(py), 2)] for px, py in self.trajectory],
            "last_seen_frame": self.last_seen_frame,
            "track_age": self.track_age,
            "direction": [round(float(self.direction[0]), 4), round(float(self.direction[1]), 4)]
            if self.direction is not None
            else None,
        }


class _DetectionsAdapter:
    """Lightweight adapter matching the Ultralytics ``Results.boxes`` interface for ``BYTETracker``."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

        if len(self.xyxy) > 0:
            cx = (self.xyxy[:, 0] + self.xyxy[:, 2]) * 0.5
            cy = (self.xyxy[:, 1] + self.xyxy[:, 3]) * 0.5
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.zeros((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def __getitem__(self, idx: Any) -> "_DetectionsAdapter":
        return _DetectionsAdapter(self.xyxy[idx], self.conf[idx], self.cls[idx])


def _bbox_center(bbox: BBox) -> Point2D:
    return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)


def _validate_frame(frame: np.ndarray) -> None:
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
    ):
        raise ValueError("frame must be a non-empty BGR image with shape (height, width, 3)")
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError("frame dimensions must be positive")


class VehicleTracker:
    """ByteTrack multi-object tracker maintaining last-N trajectories per ID (FR-04).

    Args:
        model_path: Path to YOLO ``.pt`` weights (e.g. ``"yolov8n.pt"`` or Task 3
            custom weights). Pass ``None`` if only calling ``update_from_detections``.
        tracker_config: Ultralytics tracker YAML name or path (default ``"bytetrack.yaml"``).
        max_trajectory_len: Maximum number of recent center points retained per ``track_id``.
        conf_threshold: Minimum detection confidence threshold.
        iou_threshold: NMS IoU threshold for Ultralytics inference.
        classes: Optional list/tuple of class IDs to track.
        stale_track_ttl_frames: Remove stored trajectory history after a track has
            been missing for this many frames.
        class_names: Optional mapping ``{class_id: class_name}`` used when
            ``model_path`` is ``None``.
        device: Optional inference device (e.g. ``"cpu"``, ``"0"``).
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = "yolov8n.pt",
        *,
        tracker_config: str = "bytetrack.yaml",
        max_trajectory_len: int = 30,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        classes: Optional[Sequence[int]] = None,
        stale_track_ttl_frames: int = 120,
        class_names: Optional[Mapping[int, str]] = None,
        device: Optional[str] = None,
    ) -> None:
        if max_trajectory_len < 1:
            raise ValueError("max_trajectory_len must be >= 1")
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be between 0 and 1")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if stale_track_ttl_frames < 0:
            raise ValueError("stale_track_ttl_frames must be non-negative")
        if classes is not None and any(class_id < 0 for class_id in classes):
            raise ValueError("class IDs must be non-negative")

        self.model_path = str(model_path) if model_path is not None else None
        self.tracker_config = tracker_config
        self.max_trajectory_len = int(max_trajectory_len)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.classes = list(classes) if classes is not None else None
        self.stale_track_ttl_frames = int(stale_track_ttl_frames)
        self.device = device

        self._model: Any = None
        self._byte_tracker: Any = None
        self._class_names: Dict[int, str] = dict(class_names or {})

        self._trajectories: Dict[int, Deque[Point2D]] = {}
        self._last_seen: Dict[int, int] = {}
        self._track_ages: Dict[int, int] = {}
        self._frame_counter: int = 0

    @property
    def model(self) -> Any:
        """Lazily load the Ultralytics ``YOLO`` model on first use."""
        if self._model is None:
            if not self.model_path:
                raise RuntimeError("No model_path configured; use update_from_detections() instead.")
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
            if hasattr(self._model, "names") and isinstance(self._model.names, Mapping):
                self._class_names = {int(k): str(v) for k, v in self._model.names.items()}
        return self._model

    def _ensure_standalone_bytetracker(self, frame_rate: int = 30) -> Any:
        """Initialize Ultralytics ``BYTETracker`` for pre-computed Task 3 detections."""
        if self._byte_tracker is None:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import checks

            cfg_path = checks.check_yaml(self.tracker_config)
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg_dict = yaml.safe_load(f) or {}

            args = SimpleNamespace(**cfg_dict)
            if "frame_rate" in inspect.signature(BYTETracker.__init__).parameters:
                self._byte_tracker = BYTETracker(args, frame_rate=frame_rate)
            else:
                self._byte_tracker = BYTETracker(args)
        return self._byte_tracker

    def _record_point(self, track_id: int, center: Point2D, frame_id: int) -> Tuple[Tuple[Point2D, ...], int, Optional[Point2D]]:
        buf = self._trajectories.get(track_id)
        if buf is None:
            buf = deque(maxlen=self.max_trajectory_len)
            self._trajectories[track_id] = buf
        buf.append(center)
        self._last_seen[track_id] = frame_id
        age = self._track_ages.get(track_id, 0) + 1
        self._track_ages[track_id] = age

        direction: Optional[Point2D] = None
        if len(buf) >= 2:
            p0 = buf[max(0, len(buf) - 5)]
            p1 = buf[-1]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            norm = float(np.hypot(dx, dy))
            if norm > 1e-6:
                direction = (dx / norm, dy / norm)

        return tuple(buf), age, direction

    def _build_tracked_object(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        confidence: float,
        bbox: BBox,
        frame_id: int,
    ) -> TrackedObject:
        center = _bbox_center(bbox)
        traj, age, direction = self._record_point(track_id, center, frame_id)
        return TrackedObject(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            confidence=confidence,
            bbox=bbox,
            center=center,
            trajectory=traj,
            last_seen_frame=frame_id,
            track_age=age,
            direction=direction,
        )

    def _prune_stale(self, frame_id: int) -> None:
        if self.stale_track_ttl_frames <= 0:
            return
        expired = [
            tid
            for tid, seen_frame in self._last_seen.items()
            if (frame_id - seen_frame) > self.stale_track_ttl_frames
        ]
        for tid in expired:
            self._trajectories.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._track_ages.pop(tid, None)

    def get_trajectory(self, track_id: int) -> Tuple[Point2D, ...]:
        """Return stored center-point trajectory for ``track_id``."""
        buf = self._trajectories.get(track_id)
        return tuple(buf) if buf is not None else ()

    @property
    def active_trajectories(self) -> Dict[int, Tuple[Point2D, ...]]:
        """Return a snapshot mapping ``track_id -> tuple[(cx, cy), ...]``."""
        return {tid: tuple(buf) for tid, buf in self._trajectories.items()}

    def track_frame(
        self,
        frame: np.ndarray,
        frame_id: Optional[int] = None,
    ) -> List[TrackedObject]:
        """Run YOLO detection + ByteTrack on a BGR frame and update trajectories.

        Args:
            frame: OpenCV BGR image array ``(H, W, 3)``.
            frame_id: Optional explicit frame index. Auto-increments if omitted.

        Returns:
            List of ``TrackedObject`` instances for all tracked detections in ``frame``.
        """
        _validate_frame(frame)
        if frame_id is None:
            frame_id = self._frame_counter
        self._frame_counter = frame_id + 1

        track_kwargs: Dict[str, Any] = {
            "source": frame,
            "persist": True,
            "tracker": self.tracker_config,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.classes is not None:
            track_kwargs["classes"] = self.classes
        if self.device is not None:
            track_kwargs["device"] = self.device

        results = self.model.track(**track_kwargs)
        tracked_objects: List[TrackedObject] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            ids_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

            if ids_arr is not None:
                names_map = results[0].names if isinstance(results[0].names, Mapping) else self._class_names
                for bbox_row, conf, cls_id, tid in zip(xyxy_arr, conf_arr, cls_arr, ids_arr):
                    bbox: BBox = (
                        float(bbox_row[0]),
                        float(bbox_row[1]),
                        float(bbox_row[2]),
                        float(bbox_row[3]),
                    )
                    cls_name = str(names_map.get(int(cls_id), cls_id))
                    tracked_objects.append(
                        self._build_tracked_object(
                            track_id=int(tid),
                            class_id=int(cls_id),
                            class_name=cls_name,
                            confidence=float(conf),
                            bbox=bbox,
                            frame_id=frame_id,
                        )
                    )

        self._prune_stale(frame_id)
        return tracked_objects

    def update_from_detections(
        self,
        detections: Iterable[Union[Detection, Mapping[str, Any]]],
        frame: Optional[np.ndarray] = None,
        frame_id: Optional[int] = None,
        frame_rate: int = 30,
    ) -> List[TrackedObject]:
        """Update ByteTrack using pre-computed detections from Task 3.

        Args:
            detections: Iterable of ``Detection`` objects or dicts with keys
                ``bbox``, ``confidence``, ``class_id``, and optional ``class_name``.
            frame: Optional image array passed to Ultralytics ``BYTETracker.update``.
            frame_id: Optional frame index. Auto-increments if omitted.
            frame_rate: Video FPS used if initializing standalone ``BYTETracker``.

        Returns:
            List of ``TrackedObject`` instances with persistent ``track_id`` and
            updated center-point trajectories.
        """
        if frame is not None:
            _validate_frame(frame)
        if frame_rate <= 0:
            raise ValueError("frame_rate must be positive")
        if frame_id is None:
            frame_id = self._frame_counter
        self._frame_counter = frame_id + 1

        norm_dets = [Detection.from_any(d, self._class_names) for d in detections]
        if self.classes is not None:
            allowed = set(self.classes)
            norm_dets = [d for d in norm_dets if d.class_id in allowed]
        norm_dets = [d for d in norm_dets if d.confidence >= self.conf_threshold]

        for d in norm_dets:
            if d.class_name and d.class_id not in self._class_names:
                self._class_names[d.class_id] = d.class_name

        tracker = self._ensure_standalone_bytetracker(frame_rate=frame_rate)

        if norm_dets:
            xyxy = np.array([d.bbox for d in norm_dets], dtype=np.float32)
            conf = np.array([d.confidence for d in norm_dets], dtype=np.float32)
            cls = np.array([d.class_id for d in norm_dets], dtype=np.float32)
        else:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            conf = np.zeros((0,), dtype=np.float32)
            cls = np.zeros((0,), dtype=np.float32)

        adapter = _DetectionsAdapter(xyxy=xyxy, conf=conf, cls=cls)
        tracks_out = tracker.update(adapter, img=frame)

        tracked_objects: List[TrackedObject] = []
        # Ultralytics BYTETracker.update returns ndarray rows:
        # [x1, y1, x2, y2, track_id, score, cls, idx]
        if tracks_out is not None and len(tracks_out) > 0:
            for row in tracks_out:
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                tid = int(row[4])
                score = float(row[5]) if len(row) > 5 else 1.0
                cls_id = int(row[6]) if len(row) > 6 else 0
                bbox: BBox = (x1, y1, x2, y2)
                cls_name = self._class_names.get(cls_id, str(cls_id))
                tracked_objects.append(
                    self._build_tracked_object(
                        track_id=tid,
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=score,
                        bbox=bbox,
                        frame_id=frame_id,
                    )
                )

        self._prune_stale(frame_id)
        return tracked_objects

    def reset(self) -> None:
        """Reset ByteTrack state and clear stored trajectories."""
        self._trajectories.clear()
        self._last_seen.clear()
        self._track_ages.clear()
        self._frame_counter = 0
        self._byte_tracker = None
        if self._model is not None and hasattr(self._model, "predictor") and self._model.predictor is not None:
            if hasattr(self._model.predictor, "trackers"):
                self._model.predictor.trackers = []
