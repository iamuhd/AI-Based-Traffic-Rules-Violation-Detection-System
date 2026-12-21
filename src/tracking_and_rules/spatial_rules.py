"""Modular spatial violation rules for Task 4 (FR-05, FR-06, FR-07, FR-08, FR-09, FR-16).

This module evaluates tracked objects and detections against per-camera scene
geometry loaded from ``scene_config.json`` and produces structured candidate
events for downstream evidence logging and review.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)
Point2D = Tuple[float, float]
RULE_VERSION = "1.0.0"
VALID_SIGNAL_STATES = frozenset({"RED", "YELLOW", "GREEN"})
SPATIAL_RULE_CLASS_NAMES = frozenset(
    {
        "bicycle",
        "bike",
        "bus",
        "car",
        "motor",
        "motorbike",
        "motorcycle",
        "moped",
        "rider",
        "scooter",
        "truck",
        "van",
        "vehicle",
    }
)


def _validate_point(point: Point2D, name: str) -> None:
    if len(point) != 2 or not all(math.isfinite(float(value)) for value in point):
        raise ValueError(f"{name} must contain two finite coordinates")


def _validate_vector(vector: Point2D, name: str) -> None:
    _validate_point(vector, name)
    if math.hypot(float(vector[0]), float(vector[1])) <= 1e-8:
        raise ValueError(f"{name} must not be a zero vector")


def _validate_signal_states(states: Sequence[str], name: str) -> None:
    invalid = [state for state in states if str(state).upper() not in VALID_SIGNAL_STATES]
    if invalid:
        raise ValueError(f"{name} contains invalid signal state(s): {invalid}")


def _validate_signal_state(state: str) -> str:
    signal = str(state).strip().upper()
    if signal not in VALID_SIGNAL_STATES:
        raise ValueError(
            f"Invalid traffic-light state {state!r}; expected one of "
            f"{sorted(VALID_SIGNAL_STATES)}"
        )
    return signal


def _validate_bbox(bbox: BBox, name: str = "bbox") -> None:
    if len(bbox) != 4 or not all(math.isfinite(float(value)) for value in bbox):
        raise ValueError(f"{name} must contain four finite coordinates")
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name} must have non-negative origin and positive area")


def _validate_polygon_coords(coords: Sequence[Point2D], name: str) -> None:
    if len(coords) < 3:
        raise ValueError(f"{name} must contain at least three points")
    for point in coords:
        _validate_point(point, name)
    polygon = Polygon(coords)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError(f"{name} must define a valid polygon with positive area")


def _is_spatial_rule_track(track: TrackLike) -> bool:
    return str(track.class_name).strip().lower() in SPATIAL_RULE_CLASS_NAMES


def _validate_track(track: TrackLike) -> None:
    if int(track.track_id) < 0:
        raise ValueError("track_id must be non-negative")
    _validate_bbox(track.bbox, "track bbox")
    _validate_point(track.center, "track center")
    for point in track.trajectory:
        _validate_point(point, "track trajectory point")
    confidence = float(track.confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("track confidence must be finite and between 0 and 1")


class TrackLike(Protocol):
    """Minimal structural interface expected from ``tracker.TrackedObject``."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    center: Point2D
    trajectory: Sequence[Point2D]


@dataclass(frozen=True)
class StopLineConfig:
    """Stop-line segment and directional crossing rules (FR-06, FR-16)."""

    id: str
    p1: Point2D
    p2: Point2D
    crossing_direction: Optional[Point2D] = None
    active_on_signal: Tuple[str, ...] = ("RED",)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("stop-line id must not be empty")
        _validate_point(self.p1, f"stop line {self.id!r} p1")
        _validate_point(self.p2, f"stop line {self.id!r} p2")
        if self.p1 == self.p2:
            raise ValueError(f"stop line {self.id!r} must have distinct endpoints")
        if self.crossing_direction is not None:
            _validate_vector(self.crossing_direction, f"stop line {self.id!r} crossing_direction")
        _validate_signal_states(self.active_on_signal, f"stop line {self.id!r} active_on_signal")
        object.__setattr__(
            self,
            "active_on_signal",
            tuple(str(state).upper() for state in self.active_on_signal),
        )

    @property
    def geometry(self) -> LineString:
        """Return Shapely ``LineString`` for this stop line."""
        return LineString([self.p1, self.p2])


@dataclass(frozen=True)
class LaneConfig:
    """Lane polygon and allowed travel direction vector (FR-07, FR-16)."""

    id: str
    name: str
    polygon_coords: Tuple[Point2D, ...]
    allowed_direction: Point2D
    wrong_way_angle_threshold_deg: float = 110.0
    min_displacement_px: float = 15.0

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("lane id must not be empty")
        _validate_polygon_coords(self.polygon_coords, f"lane {self.id!r} polygon")
        _validate_vector(self.allowed_direction, f"lane {self.id!r} allowed_direction")
        if (
            not math.isfinite(self.wrong_way_angle_threshold_deg)
            or not 0 <= self.wrong_way_angle_threshold_deg <= 180
        ):
            raise ValueError(f"lane {self.id!r} wrong_way_angle_threshold_deg must be between 0 and 180")
        if not math.isfinite(self.min_displacement_px) or self.min_displacement_px < 0:
            raise ValueError(f"lane {self.id!r} min_displacement_px must be non-negative")

    @property
    def polygon(self) -> Polygon:
        """Return Shapely ``Polygon`` for this lane."""
        return Polygon(self.polygon_coords)


@dataclass(frozen=True)
class RestrictedZoneConfig:
    """No-entry / restricted zone polygon for boundary violations (FR-08, FR-16)."""

    id: str
    name: str
    violation_type: str
    polygon_coords: Tuple[Point2D, ...]
    min_iou_or_overlap_ratio: float = 0.15
    active_on_signal: Optional[Tuple[str, ...]] = None
    min_dwell_frames: int = 1

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.violation_type.strip():
            raise ValueError("restricted-zone id and violation_type must not be empty")
        _validate_polygon_coords(self.polygon_coords, f"restricted zone {self.id!r} polygon")
        if (
            not math.isfinite(self.min_iou_or_overlap_ratio)
            or not 0 <= self.min_iou_or_overlap_ratio <= 1
        ):
            raise ValueError(
                f"restricted zone {self.id!r} min_iou_or_overlap_ratio must be in [0, 1]"
            )
        if self.min_dwell_frames < 1:
            raise ValueError(f"restricted zone {self.id!r} min_dwell_frames must be >= 1")
        if self.active_on_signal is not None:
            _validate_signal_states(
                self.active_on_signal,
                f"restricted zone {self.id!r} active_on_signal",
            )
            object.__setattr__(
                self,
                "active_on_signal",
                tuple(str(state).upper() for state in self.active_on_signal),
            )

    @property
    def polygon(self) -> Polygon:
        """Return Shapely ``Polygon`` for this restricted zone."""
        return Polygon(self.polygon_coords)


@dataclass
class SceneConfig:
    """Complete spatial configuration for a single camera scene (FR-16)."""

    scene_id: str
    description: str
    reference_resolution: Tuple[int, int]
    traffic_light_state: str = "RED"
    scene_version: int = 1
    traffic_light_roi: Optional[BBox] = None
    stop_lines: List[StopLineConfig] = field(default_factory=list)
    lanes: List[LaneConfig] = field(default_factory=list)
    restricted_zones: List[RestrictedZoneConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.scene_id.strip():
            raise ValueError("scene_id must not be empty")
        width, height = self.reference_resolution
        if width <= 0 or height <= 0:
            raise ValueError("reference_resolution dimensions must be positive")
        if self.scene_version < 1:
            raise ValueError("scene_version must be positive")
        self.traffic_light_state = _validate_signal_state(self.traffic_light_state)
        if self.traffic_light_roi is not None:
            _validate_bbox(self.traffic_light_roi, "traffic_light_roi")
            x1, y1, x2, y2 = self.traffic_light_roi
            if x2 > width or y2 > height:
                raise ValueError("traffic_light_roi must be within reference_resolution")
        for line in self.stop_lines:
            for point in (line.p1, line.p2):
                self._validate_scene_point(point, f"stop line {line.id!r}")
        for lane in self.lanes:
            for point in lane.polygon_coords:
                self._validate_scene_point(point, f"lane {lane.id!r}")
        for zone in self.restricted_zones:
            for point in zone.polygon_coords:
                self._validate_scene_point(point, f"restricted zone {zone.id!r}")

    def _validate_scene_point(self, point: Point2D, name: str) -> None:
        width, height = self.reference_resolution
        if not 0 <= point[0] <= width or not 0 <= point[1] <= height:
            raise ValueError(f"{name} coordinates must be within reference_resolution")

    def scaled_to(self, width: int, height: int) -> "SceneConfig":
        """Return a copy scaled from ``reference_resolution`` to ``(width, height)``."""
        if width <= 0 or height <= 0:
            raise ValueError("target frame dimensions must be positive")
        ref_w, ref_h = self.reference_resolution
        if width == ref_w and height == ref_h:
            return self

        sx = width / float(ref_w)
        sy = height / float(ref_h)

        def _scale_pt(pt: Point2D) -> Point2D:
            return (pt[0] * sx, pt[1] * sy)

        scaled_stop_lines = [
            StopLineConfig(
                id=sl.id,
                p1=_scale_pt(sl.p1),
                p2=_scale_pt(sl.p2),
                crossing_direction=(
                    (sl.crossing_direction[0] * sx, sl.crossing_direction[1] * sy)
                    if sl.crossing_direction is not None
                    else None
                ),
                active_on_signal=sl.active_on_signal,
            )
            for sl in self.stop_lines
        ]
        scaled_lanes = [
            LaneConfig(
                id=lane.id,
                name=lane.name,
                polygon_coords=tuple(_scale_pt(pt) for pt in lane.polygon_coords),
                allowed_direction=(
                    lane.allowed_direction[0] * sx,
                    lane.allowed_direction[1] * sy,
                ),
                wrong_way_angle_threshold_deg=lane.wrong_way_angle_threshold_deg,
                min_displacement_px=(
                    lane.min_displacement_px
                    * math.hypot(lane.allowed_direction[0] * sx, lane.allowed_direction[1] * sy)
                    / math.hypot(lane.allowed_direction[0], lane.allowed_direction[1])
                ),
            )
            for lane in self.lanes
        ]
        scaled_zones = [
            RestrictedZoneConfig(
                id=zone.id,
                name=zone.name,
                violation_type=zone.violation_type,
                polygon_coords=tuple(_scale_pt(pt) for pt in zone.polygon_coords),
                min_iou_or_overlap_ratio=zone.min_iou_or_overlap_ratio,
                active_on_signal=zone.active_on_signal,
                min_dwell_frames=zone.min_dwell_frames,
            )
            for zone in self.restricted_zones
        ]
        scaled_tl_roi = (
            (
                self.traffic_light_roi[0] * sx,
                self.traffic_light_roi[1] * sy,
                self.traffic_light_roi[2] * sx,
                self.traffic_light_roi[3] * sy,
            )
            if self.traffic_light_roi is not None
            else None
        )
        return SceneConfig(
            scene_id=self.scene_id,
            description=self.description,
            reference_resolution=(width, height),
            traffic_light_state=self.traffic_light_state,
            scene_version=self.scene_version,
            traffic_light_roi=scaled_tl_roi,
            stop_lines=scaled_stop_lines,
            lanes=scaled_lanes,
            restricted_zones=scaled_zones,
        )


@dataclass
class ViolationEvent:
    """Unconfirmed violation candidate emitted by Task 4 for downstream review."""

    violation_type: str
    track_id: int
    class_name: str
    confidence: float
    frame_id: int
    timestamp_sec: float
    bbox: BBox
    center: Point2D
    scene_id: str
    rule_id: str
    description: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    rule_version: str = RULE_VERSION
    scene_version: int = 1
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> Dict[str, Any]:
        """Serialize an unconfirmed candidate for downstream review workflows."""
        data = asdict(self)
        data["candidate_status"] = "pending_review"
        data["bbox"] = [round(float(v), 2) for v in self.bbox]
        data["center"] = [round(float(v), 2) for v in self.center]
        return data


def load_scene_config(
    config_path: Optional[str | Path] = None,
    scene_id: Optional[str] = None,
) -> SceneConfig:
    """Load camera scene geometry from ``scene_config.json`` (FR-16).

    Args:
        config_path: Path to JSON config file. Defaults to ``scene_config.json``
            next to this module.
        scene_id: Key under ``"scenes"``. Uses ``"default_scene"`` when omitted.

    Returns:
        Parsed ``SceneConfig`` instance.
    """
    path = Path(config_path) if config_path else Path(__file__).with_name("scene_config.json")
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    scenes = raw.get("scenes", {})
    selected_id = scene_id or raw.get("default_scene")
    if not selected_id or selected_id not in scenes:
        available = ", ".join(sorted(scenes.keys()))
        raise KeyError(f"Scene '{selected_id}' not found in {path}. Available: [{available}]")

    s = scenes[selected_id]
    res = s.get("reference_resolution", [1280, 720])

    stop_lines = [
        StopLineConfig(
            id=sl["id"],
            p1=(float(sl["p1"][0]), float(sl["p1"][1])),
            p2=(float(sl["p2"][0]), float(sl["p2"][1])),
            crossing_direction=(
                (float(sl["crossing_direction"][0]), float(sl["crossing_direction"][1]))
                if sl.get("crossing_direction") is not None
                else None
            ),
            active_on_signal=tuple(sig.upper() for sig in sl.get("active_on_signal", ["RED"])),
        )
        for sl in s.get("stop_lines", [])
    ]

    lanes = [
        LaneConfig(
            id=ln["id"],
            name=ln.get("name", ln["id"]),
            polygon_coords=tuple((float(p[0]), float(p[1])) for p in ln["polygon"]),
            allowed_direction=(float(ln["allowed_direction"][0]), float(ln["allowed_direction"][1])),
            wrong_way_angle_threshold_deg=float(ln.get("wrong_way_angle_threshold_deg", 110.0)),
            min_displacement_px=float(ln.get("min_displacement_px", 15.0)),
        )
        for ln in s.get("lanes", [])
    ]

    restricted_zones = [
        RestrictedZoneConfig(
            id=rz["id"],
            name=rz.get("name", rz["id"]),
            violation_type=rz.get("violation_type", "LANE_BOUNDARY_VIOLATION"),
            polygon_coords=tuple((float(p[0]), float(p[1])) for p in rz["polygon"]),
            min_iou_or_overlap_ratio=float(rz.get("min_iou_or_overlap_ratio", 0.15)),
            active_on_signal=(
                tuple(sig.upper() for sig in rz["active_on_signal"])
                if rz.get("active_on_signal") is not None
                else None
            ),
            min_dwell_frames=int(rz.get("min_dwell_frames", 1)),
        )
        for rz in s.get("restricted_zones", [])
    ]

    raw_tl = s.get("traffic_light_roi")
    tl_roi: Optional[BBox] = (
        (float(raw_tl[0]), float(raw_tl[1]), float(raw_tl[2]), float(raw_tl[3]))
        if raw_tl is not None and len(raw_tl) == 4
        else None
    )

    return SceneConfig(
        scene_id=selected_id,
        description=s.get("description", ""),
        reference_resolution=(int(res[0]), int(res[1])),
        traffic_light_state=str(s.get("traffic_light_state", "RED")).upper(),
        scene_version=int(s.get("scene_version", 1)),
        traffic_light_roi=tl_roi,
        stop_lines=stop_lines,
        lanes=lanes,
        restricted_zones=restricted_zones,
    )


def _normalize_vector(vec: Point2D) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return None
    return arr / norm


def _bbox_iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _overlap_ratio_of_inner(inner: BBox, outer: BBox) -> float:
    """Return fraction of ``inner`` box area covered by ``outer`` box."""
    ax1, ay1, ax2, ay2 = inner
    bx1, by1, bx2, by2 = outer
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inner_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    if inner_area <= 0.0:
        return 0.0
    return (inter_w * inter_h) / inner_area


def check_stop_line_crossing(
    track: TrackLike,
    stop_lines: Sequence[StopLineConfig],
    traffic_light_state: str,
    frame_id: int = 0,
    timestamp_sec: float = 0.0,
    scene_id: str = "default",
    lookback_steps: int = 1,
) -> List[ViolationEvent]:
    """Detect red-light stop-line crossings using line-segment intersection (FR-06).

    Checks whether the vehicle's trajectory segment ``P_{t-k} -> P_t`` intersects
    an active stop line while traveling in the line's configured crossing direction.

    Args:
        track: Tracked vehicle with ``trajectory`` containing at least 2 points.
        stop_lines: Configured stop-line segments for the camera scene.
        traffic_light_state: Current signal state (e.g. ``"RED"``, ``"GREEN"``).
        frame_id: Current video frame index.
        timestamp_sec: Current timestamp in seconds.
        scene_id: Camera scene identifier.
        lookback_steps: Number of trajectory steps back for segment endpoint
            (default ``1`` checks the latest frame-to-frame step ``traj[-2] -> traj[-1]``).

    Returns:
        List of ``ViolationEvent`` instances for each crossed stop line.
    """
    _validate_track(track)
    if not _is_spatial_rule_track(track):
        return []
    traffic_light_state = _validate_signal_state(traffic_light_state)
    if len(track.trajectory) < 2:
        return []

    signal = traffic_light_state.upper()
    idx_prev = max(0, len(track.trajectory) - 1 - max(1, lookback_steps))
    p_prev = track.trajectory[idx_prev]
    p_curr = track.trajectory[-1]
    if p_prev == p_curr:
        return []

    motion_vec = np.array([p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]], dtype=np.float64)
    motion_seg = LineString([p_prev, p_curr])
    violations: List[ViolationEvent] = []

    for sl in stop_lines:
        if sl.active_on_signal and signal not in sl.active_on_signal:
            continue

        if not motion_seg.intersects(sl.geometry):
            continue

        if sl.crossing_direction is not None:
            dir_vec = _normalize_vector(sl.crossing_direction)
            if dir_vec is not None and float(np.dot(motion_vec, dir_vec)) <= 0.0:
                continue

        intersection_pt = motion_seg.intersection(sl.geometry)
        violations.append(
            ViolationEvent(
                violation_type="RED_LIGHT_VIOLATION",
                track_id=track.track_id,
                class_name=track.class_name,
                confidence=track.confidence,
                frame_id=frame_id,
                timestamp_sec=timestamp_sec,
                bbox=track.bbox,
                center=track.center,
                scene_id=scene_id,
                rule_id=sl.id,
                description=f"{track.class_name} #{track.track_id} crossed {sl.id} on {signal}",
                metadata={
                    "traffic_light_state": signal,
                    "p_prev": [round(p_prev[0], 2), round(p_prev[1], 2)],
                    "p_curr": [round(p_curr[0], 2), round(p_curr[1], 2)],
                    "intersection_wkt": intersection_pt.wkt,
                },
            )
        )
    return violations


def check_wrong_way_driving(
    track: TrackLike,
    lanes: Sequence[LaneConfig],
    frame_id: int = 0,
    timestamp_sec: float = 0.0,
    scene_id: str = "default",
    lookback_points: int = 8,
) -> List[ViolationEvent]:
    """Detect wrong-way driving by comparing displacement vs allowed lane vector (FR-07).

    Args:
        track: Tracked vehicle with recent center-point ``trajectory``.
        lanes: Configured lane polygons and allowed direction vectors.
        frame_id: Current video frame index.
        timestamp_sec: Current timestamp in seconds.
        scene_id: Camera scene identifier.
        lookback_points: Trajectory window size used to smooth bounding-box jitter.

    Returns:
        List of ``ViolationEvent`` instances if driving opposite to lane direction.
    """
    _validate_track(track)
    if not _is_spatial_rule_track(track):
        return []
    if len(track.trajectory) < 2:
        return []

    start_idx = max(0, len(track.trajectory) - max(2, lookback_points))
    p_start = track.trajectory[start_idx]
    p_end = track.trajectory[-1]

    disp = np.array([p_end[0] - p_start[0], p_end[1] - p_start[1]], dtype=np.float64)
    disp_norm = float(np.linalg.norm(disp))
    if disp_norm < 1e-6:
        return []

    disp_unit = disp / disp_norm
    curr_pt = Point(p_end[0], p_end[1])
    violations: List[ViolationEvent] = []

    for lane in lanes:
        if disp_norm < lane.min_displacement_px:
            continue

        if not lane.polygon.covers(curr_pt):
            continue

        allowed_unit = _normalize_vector(lane.allowed_direction)
        if allowed_unit is None:
            continue

        cos_sim = float(np.clip(np.dot(disp_unit, allowed_unit), -1.0, 1.0))
        angle_deg = math.degrees(math.acos(cos_sim))

        if angle_deg > lane.wrong_way_angle_threshold_deg:
            violations.append(
                ViolationEvent(
                    violation_type="WRONG_WAY_DRIVING",
                    track_id=track.track_id,
                    class_name=track.class_name,
                    confidence=track.confidence,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    bbox=track.bbox,
                    center=track.center,
                    scene_id=scene_id,
                    rule_id=lane.id,
                    description=(
                        f"{track.class_name} #{track.track_id} moving wrong way in "
                        f"{lane.name} ({angle_deg:.1f} deg off allowed vector)"
                    ),
                    metadata={
                        "lane_name": lane.name,
                        "angle_deg": round(angle_deg, 2),
                        "threshold_deg": lane.wrong_way_angle_threshold_deg,
                        "displacement_px": round(disp_norm, 2),
                        "displacement_unit": [round(float(disp_unit[0]), 3), round(float(disp_unit[1]), 3)],
                        "allowed_direction": list(lane.allowed_direction),
                    },
                )
            )
    return violations


def check_polygon_boundary_violation(
    track: TrackLike,
    restricted_zones: Sequence[RestrictedZoneConfig],
    traffic_light_state: str = "RED",
    frame_id: int = 0,
    timestamp_sec: float = 0.0,
    scene_id: str = "default",
) -> List[ViolationEvent]:
    """Detect lane-divider / restricted-zone boundary violations via Shapely polygons (FR-08).

    Args:
        track: Tracked vehicle with ``bbox`` and ``center``.
        restricted_zones: Configured Shapely restricted/no-entry polygons.
        traffic_light_state: Current signal state (used if a zone specifies
            ``active_on_signal``, such as a stop-box keep-clear zone on RED).
        frame_id: Current video frame index.
        timestamp_sec: Current timestamp in seconds.
        scene_id: Camera scene identifier.

    Returns:
        List of ``ViolationEvent`` instances for each violated zone.
    """
    _validate_track(track)
    if not _is_spatial_rule_track(track):
        return []
    x1, y1, x2, y2 = track.bbox
    if x2 <= x1 or y2 <= y1:
        return []

    vehicle_poly = box(x1, y1, x2, y2)
    vehicle_area = vehicle_poly.area
    if vehicle_area <= 0.0:
        return []

    signal = _validate_signal_state(traffic_light_state)
    violations: List[ViolationEvent] = []

    for zone in restricted_zones:
        if zone.active_on_signal is not None and signal not in zone.active_on_signal:
            continue

        z_poly = zone.polygon
        if not vehicle_poly.intersects(z_poly):
            continue

        inter_area = vehicle_poly.intersection(z_poly).area
        overlap_ratio = inter_area / vehicle_area

        if overlap_ratio >= zone.min_iou_or_overlap_ratio and overlap_ratio > 0.0:
            violations.append(
                ViolationEvent(
                    violation_type=zone.violation_type,
                    track_id=track.track_id,
                    class_name=track.class_name,
                    confidence=track.confidence,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    bbox=track.bbox,
                    center=track.center,
                    scene_id=scene_id,
                    rule_id=zone.id,
                    description=(
                        f"{track.class_name} #{track.track_id} encroached {zone.name} "
                        f"({overlap_ratio * 100:.1f}% overlap)"
                    ),
                    metadata={
                        "zone_name": zone.name,
                        "overlap_ratio": round(overlap_ratio, 4),
                        "threshold_ratio": zone.min_iou_or_overlap_ratio,
                        "traffic_light_state": signal,
                    },
                )
            )
    return violations


def check_rider_safety_compliance(
    tracks: Sequence[TrackLike],
    frame_id: int = 0,
    timestamp_sec: float = 0.0,
    scene_id: str = "default",
    *,
    require_explicit_ppe: bool = False,
    rider_classes: Tuple[str, ...] = ("motorcycle", "motorbike", "motor", "rider"),
    person_classes: Tuple[str, ...] = ("person",),
    helmet_classes: Tuple[str, ...] = ("helmet", "with_helmet"),
    no_helmet_classes: Tuple[str, ...] = ("no_helmet", "without_helmet"),
    vehicle_classes: Tuple[str, ...] = ("car", "truck", "bus"),
    seatbelt_classes: Tuple[str, ...] = ("seatbelt", "with_seatbelt"),
    no_seatbelt_classes: Tuple[str, ...] = ("no_seatbelt", "without_seatbelt"),
) -> List[ViolationEvent]:
    """Spatial association stub for rider-to-helmet (FR-05) and driver-to-seatbelt (FR-09).

    How this stub integrates with Task 3:
      * **Helmet association (FR-05):** Associates ``person`` boxes sitting on/overlapping
        ``motorcycle`` boxes (or direct ``rider`` boxes from Task 3) and inspects the
        upper head ROI (top 45% of rider bbox, expanded slightly upward) for
        ``helmet`` vs ``no_helmet`` detections.
      * **Seatbelt association (FR-09):** Inspects the upper cabin / windshield ROI
        of passenger vehicles (or ``driver`` detections inside vehicles) for
        ``seatbelt`` vs ``no_seatbelt`` detections.
      * **Pretrained COCO fallback:** When running ``demo_runner.py`` with standard
        ``yolov8n.pt`` (which has ``person``/``motorcycle``/``car`` but no PPE classes),
        leave ``require_explicit_ppe=False`` so explicit ``no_helmet`` / ``no_seatbelt``
        classes trigger violations immediately once Task 3 weights arrive, without
        generating false alarms from missing COCO labels. Set ``require_explicit_ppe=True``
        when Task 3's custom helmet/seatbelt model is loaded to also flag missing
        ``helmet`` / ``seatbelt`` boxes as violations.

    Returns:
        List of ``ViolationEvent`` instances for detected safety violations.
    """
    for track in tracks:
        _validate_track(track)
    violations: List[ViolationEvent] = []

    persons = [t for t in tracks if t.class_name.lower() in person_classes]
    motorcycles = [t for t in tracks if t.class_name.lower() in rider_classes]
    helmets = [t for t in tracks if t.class_name.lower() in helmet_classes]
    no_helmets = [t for t in tracks if t.class_name.lower() in no_helmet_classes]

    vehicles = [t for t in tracks if t.class_name.lower() in vehicle_classes]
    seatbelts = [t for t in tracks if t.class_name.lower() in seatbelt_classes]
    no_seatbelts = [t for t in tracks if t.class_name.lower() in no_seatbelt_classes]

    # --- 1. Build candidate rider boxes (direct rider class OR person overlapping motorcycle) ---
    rider_candidates: List[Tuple[TrackLike, Optional[TrackLike]]] = []
    matched_person_ids = set()

    for moto in motorcycles:
        mx1, my1, mx2, my2 = moto.bbox
        # Expand motorcycle box upward to capture rider torso/head above seat
        expanded_moto: BBox = (mx1 - 0.1 * (mx2 - mx1), my1 - 0.65 * (my2 - my1), mx2 + 0.1 * (mx2 - mx1), my2)
        found_person = False
        for person in persons:
            if _overlap_ratio_of_inner(person.bbox, expanded_moto) >= 0.25 or _bbox_iou(person.bbox, expanded_moto) >= 0.15:
                rider_candidates.append((person, moto))
                matched_person_ids.add(person.track_id)
                found_person = True
        if not found_person and moto.class_name.lower() == "rider":
            rider_candidates.append((moto, None))

    # --- 2. Evaluate Helmet Compliance in Rider Head ROI (FR-05) ---
    for rider_track, moto_track in rider_candidates:
        rx1, ry1, rx2, ry2 = rider_track.bbox
        rw = max(1.0, rx2 - rx1)
        rh = max(1.0, ry2 - ry1)
        head_roi: BBox = (rx1 - 0.05 * rw, max(0.0, ry1 - 0.12 * rh), rx2 + 0.05 * rw, ry1 + 0.45 * rh)

        explicit_no_helmet = [
            nh for nh in no_helmets if _overlap_ratio_of_inner(nh.bbox, head_roi) >= 0.3 or _bbox_iou(nh.bbox, head_roi) >= 0.15
        ]
        matched_helmet = [
            hm for hm in helmets if _overlap_ratio_of_inner(hm.bbox, head_roi) >= 0.3 or _bbox_iou(hm.bbox, head_roi) >= 0.15
        ]

        if explicit_no_helmet or (require_explicit_ppe and not matched_helmet):
            violations.append(
                ViolationEvent(
                    violation_type="NO_HELMET_VIOLATION",
                    track_id=rider_track.track_id,
                    class_name=rider_track.class_name,
                    confidence=explicit_no_helmet[0].confidence if explicit_no_helmet else rider_track.confidence,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    bbox=rider_track.bbox,
                    center=rider_track.center,
                    scene_id=scene_id,
                    rule_id="rider_helmet_association",
                    description=f"Rider #{rider_track.track_id} detected without helmet",
                    metadata={
                        "mode": "custom_ppe" if require_explicit_ppe else "explicit_negative_class",
                        "head_roi": [round(v, 1) for v in head_roi],
                        "associated_vehicle_id": moto_track.track_id if moto_track else None,
                        "explicit_no_helmet_count": len(explicit_no_helmet),
                    },
                )
            )

    # Also catch standalone no_helmet detections even if motorcycle wasn't separately matched
    if not rider_candidates and no_helmets:
        for nh in no_helmets:
            violations.append(
                ViolationEvent(
                    violation_type="NO_HELMET_VIOLATION",
                    track_id=nh.track_id,
                    class_name=nh.class_name,
                    confidence=nh.confidence,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    bbox=nh.bbox,
                    center=nh.center,
                    scene_id=scene_id,
                    rule_id="rider_helmet_association",
                    description=f"No-helmet detection #{nh.track_id}",
                    metadata={"mode": "standalone_negative_class"},
                )
            )

    # --- 3. Evaluate Seatbelt Compliance in Vehicle Cabin ROI (FR-09) ---
    for veh in vehicles:
        vx1, vy1, vx2, vy2 = veh.bbox
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        # Upper-half cabin / windshield region where driver & seatbelt are visible
        cabin_roi: BBox = (vx1 + 0.05 * vw, vy1 + 0.05 * vh, vx2 - 0.05 * vw, vy1 + 0.60 * vh)

        explicit_no_seatbelt = [
            ns for ns in no_seatbelts if _overlap_ratio_of_inner(ns.bbox, cabin_roi) >= 0.25 or _bbox_iou(ns.bbox, cabin_roi) >= 0.1
        ]
        matched_seatbelt = [
            sb for sb in seatbelts if _overlap_ratio_of_inner(sb.bbox, cabin_roi) >= 0.25 or _bbox_iou(sb.bbox, cabin_roi) >= 0.1
        ]

        if explicit_no_seatbelt or (require_explicit_ppe and not matched_seatbelt):
            violations.append(
                ViolationEvent(
                    violation_type="NO_SEATBELT_VIOLATION",
                    track_id=veh.track_id,
                    class_name=veh.class_name,
                    confidence=explicit_no_seatbelt[0].confidence if explicit_no_seatbelt else veh.confidence,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    bbox=veh.bbox,
                    center=veh.center,
                    scene_id=scene_id,
                    rule_id="driver_seatbelt_association",
                    description=f"{veh.class_name} #{veh.track_id} driver detected without seatbelt",
                    metadata={
                        "mode": "custom_ppe" if require_explicit_ppe else "explicit_negative_class",
                        "cabin_roi": [round(v, 1) for v in cabin_roi],
                        "explicit_no_seatbelt_count": len(explicit_no_seatbelt),
                    },
                )
            )

    return violations


class SpatialRuleEngine:
    """Coordinator that runs all Task 4 spatial rules with per-track deduplication.

    Maintains a cooldown / deduplication cache so Task 7 receives one clean
    violation event per incident instead of duplicate alerts on consecutive frames.
    """

    def __init__(
        self,
        scene_config: SceneConfig,
        *,
        cooldown_frames: int = 45,
        wrong_way_lookback: int = 8,
        require_explicit_ppe: bool = False,
        min_consecutive_ppe_frames: int = 1,
        target_resolution: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.scene = (
            scene_config.scaled_to(*target_resolution)
            if target_resolution is not None
            else scene_config
        )
        self.cooldown_frames = max(0, int(cooldown_frames))
        self.wrong_way_lookback = max(2, int(wrong_way_lookback))
        self.require_explicit_ppe = require_explicit_ppe
        self.min_consecutive_ppe_frames = max(1, int(min_consecutive_ppe_frames))
        # Maps (track_id, violation_type, rule_id) -> last emitted frame_id
        self._last_emitted: Dict[Tuple[int, str, str], int] = {}
        # Maps (track_id, violation_type, rule_id) -> (last_seen_frame, consecutive_count)
        self._streak_counts: Dict[Tuple[int, str, str], Tuple[int, int]] = {}
        self._zone_dwell_map: Dict[str, int] = {
            z.id: max(1, int(z.min_dwell_frames)) for z in self.scene.restricted_zones
        }

    def adapt_to_frame(self, width: int, height: int) -> None:
        """Rescale scene geometry to match the video frame dimensions if needed."""
        self.scene = self.scene.scaled_to(width, height)
        self._zone_dwell_map = {
            z.id: max(1, int(z.min_dwell_frames)) for z in self.scene.restricted_zones
        }

    def set_traffic_light_state(self, state: str) -> None:
        """Update active signal state (e.g., ``'RED'``, ``'YELLOW'``, ``'GREEN'``)."""
        self.scene.traffic_light_state = _validate_signal_state(state)

    def _required_streak(self, event: ViolationEvent) -> int:
        if event.rule_id in self._zone_dwell_map:
            return self._zone_dwell_map[event.rule_id]
        if event.violation_type in ("NO_HELMET_VIOLATION", "NO_SEATBELT_VIOLATION"):
            return self.min_consecutive_ppe_frames
        return 1

    def _apply_dwell_and_cooldown(
        self,
        candidates: Iterable[ViolationEvent],
        frame_id: int,
        *,
        apply_cooldown: bool = True,
    ) -> List[ViolationEvent]:
        emitted: List[ViolationEvent] = []
        active_keys = set()

        for event in candidates:
            event.scene_version = self.scene.scene_version
            key = (event.track_id, event.violation_type, event.rule_id)
            active_keys.add(key)

            prev_seen, prev_count = self._streak_counts.get(key, (-999, 0))
            count = (prev_count + 1) if (frame_id - prev_seen) == 1 else 1
            self._streak_counts[key] = (frame_id, count)

            if count < self._required_streak(event):
                continue

            if apply_cooldown:
                prev_frame = self._last_emitted.get(key)
                if prev_frame is not None and (frame_id - prev_frame) < self.cooldown_frames:
                    continue
                self._last_emitted[key] = frame_id
            emitted.append(event)

        # Reset streaks that were not observed on this frame
        stale_keys = [k for k in self._streak_counts if k not in active_keys]
        for k in stale_keys:
            self._streak_counts.pop(k, None)

        return emitted

    def evaluate(
        self,
        tracks: Sequence[TrackLike],
        frame_id: int,
        timestamp_sec: float = 0.0,
        *,
        apply_cooldown: bool = True,
    ) -> List[ViolationEvent]:
        """Run all spatial rules for the current frame and return flagged violations."""
        if frame_id < 0:
            raise ValueError("frame_id must be non-negative")
        if not math.isfinite(timestamp_sec) or timestamp_sec < 0:
            raise ValueError("timestamp_sec must be finite and non-negative")
        self.scene.traffic_light_state = _validate_signal_state(self.scene.traffic_light_state)
        candidates: List[ViolationEvent] = []
        signal = self.scene.traffic_light_state

        for track in tracks:
            candidates.extend(
                check_stop_line_crossing(
                    track=track,
                    stop_lines=self.scene.stop_lines,
                    traffic_light_state=signal,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    scene_id=self.scene.scene_id,
                )
            )
            candidates.extend(
                check_wrong_way_driving(
                    track=track,
                    lanes=self.scene.lanes,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    scene_id=self.scene.scene_id,
                    lookback_points=self.wrong_way_lookback,
                )
            )
            candidates.extend(
                check_polygon_boundary_violation(
                    track=track,
                    restricted_zones=self.scene.restricted_zones,
                    traffic_light_state=signal,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    scene_id=self.scene.scene_id,
                )
            )

        candidates.extend(
            check_rider_safety_compliance(
                tracks=tracks,
                frame_id=frame_id,
                timestamp_sec=timestamp_sec,
                scene_id=self.scene.scene_id,
                require_explicit_ppe=self.require_explicit_ppe,
            )
        )

        return self._apply_dwell_and_cooldown(candidates, frame_id, apply_cooldown=apply_cooldown)

    def reset(self) -> None:
        """Clear cooldown and dwell history (e.g. when starting a new video stream)."""
        self._last_emitted.clear()
        self._streak_counts.clear()
