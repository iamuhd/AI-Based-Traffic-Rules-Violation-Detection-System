"""Standalone demo & visual verification runner for Task 4.

Supports:
  1. Running pretrained ``yolov8n.pt`` (or Task 3 custom ``.pt`` weights) +
     ByteTrack on a video file or live webcam feed.
  2. Running a built-in synthetic traffic scenario (``--source synthetic``)
     that feeds simulated Task 3 detections through ByteTrack + all spatial
     rules so every rule (red-light crossing, wrong-way, lane boundary, and
     helmet/seatbelt association) can be verified immediately without waiting
     for Task 3 weights or external videos.

Examples:
  # Run built-in synthetic traffic scenario (opens preview window):
  python -m src.tracking_and_rules.demo_runner --source synthetic

  # Run on a real traffic video with yolov8n.pt + ByteTrack:
  python -m src.tracking_and_rules.demo_runner --source samples/traffic.mp4 --weights yolov8n.pt

  # Run on webcam 0 and toggle signal live with [R] / [G] / [Y] keys:
  python -m src.tracking_and_rules.demo_runner --source 0
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .spatial_rules import (
    SceneConfig,
    SpatialRuleEngine,
    ViolationEvent,
    load_scene_config,
)
from .tracker import DEFAULT_COCO_TRAFFIC_CLASSES, Detection, TrackedObject, VehicleTracker

# Distinct BGR colors for HUD and overlays
COLOR_GREEN = (60, 200, 60)
COLOR_RED = (40, 40, 235)
COLOR_YELLOW = (0, 215, 255)
COLOR_ORANGE = (0, 140, 255)
COLOR_CYAN = (235, 200, 40)
COLOR_WHITE = (245, 245, 245)
COLOR_DARK_BG = (25, 25, 28)

SIGNAL_COLORS = {
    "RED": COLOR_RED,
    "YELLOW": COLOR_YELLOW,
    "GREEN": COLOR_GREEN,
}


def _track_color(track_id: int) -> Tuple[int, int, int]:
    """Deterministic bright BGR color per track_id."""
    palette = [
        (255, 180, 50),
        (80, 220, 120),
        (220, 120, 255),
        (50, 220, 240),
        (255, 130, 130),
        (140, 255, 180),
        (180, 160, 255),
    ]
    return palette[track_id % len(palette)]


def draw_scene_overlays(
    frame: np.ndarray,
    scene: SceneConfig,
) -> np.ndarray:
    """Draw lane polygons, allowed direction arrows, restricted zones, and stop lines."""
    overlay = frame.copy()

    # 1. Lane polygons + allowed direction arrow
    for lane in scene.lanes:
        pts = np.array(lane.polygon_coords, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (70, 120, 70))
        cv2.polylines(frame, [pts], isClosed=True, color=(90, 175, 90), thickness=1)

        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))
        dx, dy = lane.allowed_direction
        norm = max(1e-6, float(np.hypot(dx, dy)))
        arrow_end = (int(cx + (dx / norm) * 45), int(cy + (dy / norm) * 45))
        cv2.arrowedLine(frame, (cx, cy), arrow_end, (140, 230, 140), 2, tipLength=0.35)
        cv2.putText(
            frame,
            lane.name,
            (int(pts[:, 0].min()) + 8, int(pts[:, 1].min()) + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (180, 240, 180),
            1,
            cv2.LINE_AA,
        )

    # 2. Restricted zones
    sig = scene.traffic_light_state.upper()
    for zone in scene.restricted_zones:
        active = zone.active_on_signal is None or sig in zone.active_on_signal
        pts = np.array(zone.polygon_coords, dtype=np.int32)
        zone_color = COLOR_ORANGE if active else (110, 110, 110)
        cv2.fillPoly(overlay, [pts], zone_color)
        cv2.polylines(frame, [pts], isClosed=True, color=zone_color, thickness=2)
        cv2.putText(
            frame,
            zone.id,
            (int(pts[:, 0].min()) + 6, int(pts[:, 1].min()) + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )

    # Blend translucent zones
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

    # 3. Stop lines
    sig_color = SIGNAL_COLORS.get(sig, COLOR_RED)
    for sl in scene.stop_lines:
        p1 = (int(sl.p1[0]), int(sl.p1[1]))
        p2 = (int(sl.p2[0]), int(sl.p2[1]))
        active = not sl.active_on_signal or sig in sl.active_on_signal
        line_color = sig_color if active else COLOR_GREEN
        cv2.line(frame, p1, p2, line_color, 4, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{sl.id} [{sig}]",
            (p1[0], max(20, p1[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            line_color,
            2,
            cv2.LINE_AA,
        )

    return frame


def draw_tracks_and_alerts(
    frame: np.ndarray,
    tracks: Sequence[TrackedObject],
    frame_violations: Sequence[ViolationEvent],
    recent_alerts: Sequence[ViolationEvent],
    scene: SceneConfig,
    frame_id: int,
    total_violations: int,
) -> np.ndarray:
    """Render bounding boxes, track IDs, trajectory trails, and live violation HUD."""
    violating_ids = {v.track_id for v in frame_violations}

    for tr in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
        is_violating = tr.track_id in violating_ids
        color = COLOR_RED if is_violating else _track_color(tr.track_id)

        # Draw trajectory polyline
        if len(tr.trajectory) >= 2:
            pts = np.array([(int(round(px)), int(round(py))) for px, py in tr.trajectory], dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Draw center point
        cx, cy = int(round(tr.center[0])), int(round(tr.center[1]))
        cv2.circle(frame, (cx, cy), 4, color, -1)

        # Draw bounding box + label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_violating else 2)
        label = f"ID:{tr.track_id} {tr.class_name} {tr.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # Top-left HUD status panel
    hud_w, hud_h = 460, 110 + 22 * min(4, len(recent_alerts))
    hud = frame.copy()
    cv2.rectangle(hud, (12, 12), (12 + hud_w, 12 + hud_h), COLOR_DARK_BG, -1)
    cv2.addWeighted(hud, 0.72, frame, 0.28, 0, frame)

    sig = scene.traffic_light_state.upper()
    sig_col = SIGNAL_COLORS.get(sig, COLOR_WHITE)
    cv2.putText(
        frame,
        f"Scene: {scene.scene_id} | Frame: {frame_id}",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Signal: {sig}   Tracks: {len(tracks)}   Violations: {total_violations}",
        (24, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        sig_col,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Keys: [R/G/Y] Toggle Light  [Q] Quit",
        (24, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (190, 190, 200),
        1,
        cv2.LINE_AA,
    )

    y_cursor = 116
    for alert in list(recent_alerts)[-4:]:
        cv2.putText(
            frame,
            f"! [{alert.violation_type}] #{alert.track_id} ({alert.rule_id})",
            (24, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (100, 120, 255),
            1,
            cv2.LINE_AA,
        )
        y_cursor += 22

    return frame


def _generate_synthetic_sequence(
    num_frames: int = 120,
    width: int = 1280,
    height: int = 720,
) -> Iterable[Tuple[np.ndarray, List[Detection]]]:
    """Generate an annotated synthetic 1280x720 road scene + Task 3 detections."""
    for f_idx in range(num_frames):
        frame = np.full((height, width, 3), (48, 50, 54), dtype=np.uint8)
        # Road asphalt area & lane dashed markings
        cv2.rectangle(frame, (210, 160), (1030, 700), (62, 64, 68), -1)
        cv2.line(frame, (430, 180), (430, 680), (200, 200, 200), 2)
        cv2.line(frame, (650, 180), (650, 680), (0, 200, 240), 3)

        dets: List[Detection] = []

        # 1) Car A (Southbound Lane 1): crosses stop line (y=480) on RED around frame 45
        car_a_y = 220 + f_idx * 5.0
        if car_a_y < 660:
            box_a = (275.0, car_a_y, 375.0, car_a_y + 90.0)
            cv2.rectangle(frame, (int(box_a[0]), int(box_a[1])), (int(box_a[2]), int(box_a[3])), (180, 150, 80), -1)
            dets.append(Detection(bbox=box_a, confidence=0.92, class_id=2, class_name="car"))

        # 2) Car B (Northbound Lane): drives DOWN (+y) against [0, -1] vector -> WRONG_WAY_DRIVING
        car_b_y = 200 + f_idx * 4.5
        if car_b_y < 650:
            box_b = (780.0, car_b_y, 880.0, car_b_y + 90.0)
            cv2.rectangle(frame, (int(box_b[0]), int(box_b[1])), (int(box_b[2]), int(box_b[3])), (90, 120, 210), -1)
            dets.append(Detection(bbox=box_b, confidence=0.89, class_id=2, class_name="car"))

        # 3) Car C: straddles solid divider median (x=635..665) -> LANE_BOUNDARY_VIOLATION
        car_c_y = 610 - f_idx * 3.0
        if car_c_y > 180:
            box_c = (605.0, car_c_y, 695.0, car_c_y + 80.0)
            cv2.rectangle(frame, (int(box_c[0]), int(box_c[1])), (int(box_c[2]), int(box_c[3])), (140, 190, 190), -1)
            dets.append(Detection(bbox=box_c, confidence=0.86, class_id=2, class_name="car"))

        # 4) Rider on Motorcycle in Lane 2 (stops before stop line) + no_helmet box
        moto_y = min(350.0, 200.0 + f_idx * 2.5)
        moto_box = (500.0, moto_y + 25.0, 565.0, moto_y + 105.0)
        person_box = (505.0, moto_y, 560.0, moto_y + 90.0)
        no_helmet_box = (518.0, moto_y + 2.0, 548.0, moto_y + 28.0)
        cv2.rectangle(frame, (int(moto_box[0]), int(moto_box[1])), (int(moto_box[2]), int(moto_box[3])), (100, 100, 160), -1)
        cv2.rectangle(frame, (int(person_box[0]), int(person_box[1])), (int(person_box[2]), int(person_box[3])), (200, 190, 170), -1)
        dets.append(Detection(bbox=moto_box, confidence=0.88, class_id=3, class_name="motorcycle"))
        dets.append(Detection(bbox=person_box, confidence=0.91, class_id=0, class_name="person"))
        dets.append(Detection(bbox=no_helmet_box, confidence=0.84, class_id=99, class_name="no_helmet"))

        yield frame, dets


def run_demo(
    source: str = "synthetic",
    weights: str = "yolov8n.pt",
    config_path: Optional[str] = None,
    scene_id: Optional[str] = None,
    signal_override: Optional[str] = None,
    conf_threshold: float = 0.30,
    max_traj_len: int = 30,
    output_path: Optional[str] = None,
    events_json_path: Optional[str] = None,
    headless: bool = False,
    max_frames: Optional[int] = None,
    require_explicit_ppe: bool = False,
    condition: str = "default",
) -> List[Dict[str, object]]:
    """Run the Task 4 ByteTrack + Spatial Rules pipeline and return violation dicts."""
    scene = load_scene_config(config_path=config_path, scene_id=scene_id)
    if signal_override:
        scene.traffic_light_state = signal_override.upper()

    engine = SpatialRuleEngine(
        scene_config=scene,
        cooldown_frames=45,
        require_explicit_ppe=require_explicit_ppe,
    )

    is_synthetic = source.lower() == "synthetic"
    tracker_classes = None if (is_synthetic or weights != "yolov8n.pt") else DEFAULT_COCO_TRAFFIC_CLASSES
    tracker = VehicleTracker(
        model_path=None if is_synthetic else weights,
        tracker_config="bytetrack.yaml",
        max_trajectory_len=max_traj_len,
        conf_threshold=conf_threshold,
        classes=tracker_classes,
    )

    cap: Optional[cv2.VideoCapture] = None
    writer: Optional[cv2.VideoWriter] = None
    recent_alerts: Deque[ViolationEvent] = deque(maxlen=10)
    all_events: List[ViolationEvent] = []
    adapted_resolution = False

    try:
        if is_synthetic:
            fps = 30.0
            frame_iter = _generate_synthetic_sequence(num_frames=max_frames or 120)
        else:
            cap_source: object = int(source) if source.isdigit() else source
            cap = cv2.VideoCapture(cap_source)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video source: {source}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            def _video_iter() -> Iterable[Tuple[np.ndarray, Optional[List[Detection]]]]:
                idx = 0
                while True:
                    if max_frames is not None and idx >= max_frames:
                        break
                    ok, frm = cap.read()
                    if not ok:
                        break
                    yield frm, None
                    idx += 1

            frame_iter = _video_iter()

        for frame_id, (frame, precomputed_dets) in enumerate(frame_iter):
            h, w = frame.shape[:2]
            if not adapted_resolution:
                engine.adapt_to_frame(w, h)
                adapted_resolution = True
                if output_path:
                    out_file = Path(output_path)
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_file), fourcc, fps, (w, h))

            timestamp_sec = frame_id / fps

            if precomputed_dets is not None:
                tracked = tracker.update_from_detections(
                    precomputed_dets, frame=frame, frame_id=frame_id, frame_rate=int(round(fps))
                )
            else:
                tracked = tracker.track_frame(frame, frame_id=frame_id)

            violations = engine.evaluate(tracked, frame_id=frame_id, timestamp_sec=timestamp_sec)
            if violations:
                for ev in violations:
                    ev.metadata["condition"] = condition
                all_events.extend(violations)
                recent_alerts.extend(violations)
                for ev in violations:
                    print(f"[Frame {frame_id:04d} | {timestamp_sec:6.2f}s] {ev.violation_type}: {ev.description}")

            vis = draw_scene_overlays(frame.copy(), engine.scene)
            vis = draw_tracks_and_alerts(
                vis,
                tracks=tracked,
                frame_violations=violations,
                recent_alerts=recent_alerts,
                scene=engine.scene,
                frame_id=frame_id,
                total_violations=len(all_events),
            )

            if writer is not None:
                writer.write(vis)

            if not headless:
                cv2.imshow("Task 4 - ByteTrack & Spatial Rules Demo", vis)
                key = cv2.waitKey(25 if is_synthetic else 1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    engine.set_traffic_light_state("RED")
                elif key == ord("g"):
                    engine.set_traffic_light_state("GREEN")
                elif key == ord("y"):
                    engine.set_traffic_light_state("YELLOW")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()

    serialized = [e.to_dict() for e in all_events]
    if events_json_path:
        out_json = Path(events_json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(serialized, f, indent=2)
        print(f"Saved {len(serialized)} violation events to {out_json}")

    print(f"Done. Total flagged violations: {len(serialized)}")
    return serialized


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 4 Demo Runner: Ultralytics ByteTrack + Spatial Violation Rules"
    )
    parser.add_argument(
        "--source",
        default="synthetic",
        help="Video path, webcam index (e.g. '0'), or 'synthetic' (default: synthetic).",
    )
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="YOLO weights path (default: yolov8n.pt; swap with Task 3 best.pt later).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to scene_config.json.",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Scene key in scene_config.json (default: scene_config.json's default_scene).",
    )
    parser.add_argument(
        "--signal",
        default=None,
        choices=["RED", "YELLOW", "GREEN"],
        help="Override initial traffic light state.",
    )
    parser.add_argument("--conf", type=float, default=0.30, help="Detection confidence threshold.")
    parser.add_argument("--max-traj", type=int, default=30, help="Last N trajectory points per track_id.")
    parser.add_argument("--output", default=None, help="Optional output annotated MP4 path.")
    parser.add_argument("--events-json", default=None, help="Optional JSON path to dump Task 7 violation events.")
    parser.add_argument("--headless", action="store_true", help="Disable GUI window (for batch/CI runs).")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument(
        "--require-explicit-ppe",
        action="store_true",
        help="Enable strict missing-helmet/seatbelt flagging (use with Task 3 custom PPE weights).",
    )
    parser.add_argument(
        "--condition",
        default="default",
        help="Stratified condition tag attached to Task 7 events (e.g. day, night_raw, night_enhanced).",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run_demo(
        source=args.source,
        weights=args.weights,
        config_path=args.config,
        scene_id=args.scene,
        signal_override=args.signal,
        conf_threshold=args.conf,
        max_traj_len=args.max_traj,
        output_path=args.output,
        events_json_path=args.events_json,
        headless=args.headless,
        max_frames=args.max_frames,
        require_explicit_ppe=args.require_explicit_ppe,
        condition=args.condition,
    )
