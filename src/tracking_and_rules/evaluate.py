"""Task 4 Evaluation & Benchmark Runner (resources.md Section 4 & Architecture §12).

Evaluates ByteTrack identity stability, per-stage latency/FPS, and spatial
rule behavior (TP, FP, FN, Precision, Recall, F1) on:
  1. Built-in synthetic scenarios for behavioral smoke testing (not empirical
     accuracy evaluation).
  2. Real sequential video files (e.g., UA-DETRAC / BDD100K / local project
     footage) with pretrained or Task 3 YOLO weights for timing and tracking
     summaries. Accuracy requires separate labeled ground truth.

Outputs a JSON metrics report (default ``outputs/task4_eval_metrics.json``).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .spatial_rules import SpatialRuleEngine, load_scene_config
from .tracker import DEFAULT_COCO_TRAFFIC_CLASSES, Detection, VehicleTracker


@dataclass
class ScenarioResult:
    """Evaluation summary for a single sequential benchmark scenario."""

    name: str
    frames: int
    expected_violations: List[str]
    detected_violations: List[str]
    true_positives: int
    false_positives: int
    false_negatives: int
    gt_identities: int
    observed_track_ids: int
    id_switches: int
    gt_identity_observations: int
    matched_gt_identity_observations: int
    avg_track_ms: float
    avg_rule_ms: float


def _build_benchmark_scenarios() -> List[Dict[str, Any]]:
    """Construct positive and negative sequential scenarios for ``intersection_cam_01``."""
    scenarios: List[Dict[str, Any]] = []

    # 1. Compliant southbound vehicle stopping BEFORE stop line on RED (expect NO violations)
    frames_compliant: List[List[Tuple[str, Detection]]] = []
    for f in range(30):
        y = min(370.0, 220.0 + f * 7.0)
        frames_compliant.append(
            [("gt_car_ok", Detection(bbox=(270.0, y, 360.0, y + 80.0), confidence=0.92, class_id=2, class_name="car"))]
        )
    scenarios.append(
        {
            "name": "compliant_stop_before_red_line",
            "signal": "RED",
            "require_explicit_ppe": False,
            "frames": frames_compliant,
            "expected": set(),
        }
    )

    # 2. Red-light runner crossing stop_line_southbound on RED
    frames_red_runner: List[List[Tuple[str, Detection]]] = []
    for f in range(35):
        y = 370.0 + f * 6.0
        frames_red_runner.append(
            [("gt_red_car", Detection(bbox=(270.0, y, 360.0, y + 80.0), confidence=0.91, class_id=2, class_name="car"))]
        )
    scenarios.append(
        {
            "name": "red_light_crossing_and_stop_box",
            "signal": "RED",
            "require_explicit_ppe": False,
            "frames": frames_red_runner,
            "expected": {
                ("RED_LIGHT_VIOLATION", "gt_red_car"),
                ("STOP_LINE_ZONE_VIOLATION", "gt_red_car"),
            },
        }
    )

    # 3. Same crossing on GREEN signal -> must NOT trigger red-light or stop-box violation
    scenarios.append(
        {
            "name": "green_light_legal_crossing",
            "signal": "GREEN",
            "require_explicit_ppe": False,
            "frames": frames_red_runner,
            "expected": set(),
        }
    )

    # 4. Wrong-way driving in Northbound lane (allowed [0, -1], moving +y)
    frames_wrong_way: List[List[Tuple[str, Detection]]] = []
    for f in range(25):
        y = 200.0 + f * 6.0
        frames_wrong_way.append(
            [("gt_ww_car", Detection(bbox=(780.0, y, 880.0, y + 85.0), confidence=0.90, class_id=2, class_name="car"))]
        )
    scenarios.append(
        {
            "name": "wrong_way_in_northbound_lane",
            "signal": "GREEN",
            "require_explicit_ppe": False,
            "frames": frames_wrong_way,
            "expected": {("WRONG_WAY_DRIVING", "gt_ww_car")},
        }
    )

    # 5. Stationary vehicle with +/- 2px bounding-box jitter in Northbound lane -> NO wrong-way
    frames_jitter: List[List[Tuple[str, Detection]]] = []
    for f in range(25):
        dx = 2.0 if f % 2 == 0 else -2.0
        dy = 1.5 if f % 3 == 0 else -1.5
        frames_jitter.append(
            [("gt_parked", Detection(bbox=(780.0 + dx, 300.0 + dy, 880.0 + dx, 385.0 + dy), confidence=0.88, class_id=2, class_name="car"))]
        )
    scenarios.append(
        {
            "name": "stationary_jitter_no_false_wrong_way",
            "signal": "GREEN",
            "require_explicit_ppe": False,
            "frames": frames_jitter,
            "expected": set(),
        }
    )

    # 6. Lane boundary encroachment onto center solid divider median
    frames_median: List[List[Tuple[str, Detection]]] = []
    for f in range(20):
        y = 240.0 + f * 4.0
        frames_median.append(
            [("gt_med_car", Detection(bbox=(610.0, y, 690.0, y + 80.0), confidence=0.89, class_id=2, class_name="car"))]
        )
    scenarios.append(
        {
            "name": "solid_divider_boundary_encroachment",
            "signal": "GREEN",
            "require_explicit_ppe": False,
            "frames": frames_median,
            "expected": {("LANE_BOUNDARY_VIOLATION", "gt_med_car")},
        }
    )

    # 7. BDD100K 'motor' + 'rider' with missing helmet (require_explicit_ppe=True)
    frames_no_helmet: List[List[Tuple[str, Detection]]] = []
    for f in range(20):
        y = 210.0 + f * 4.0
        frames_no_helmet.append(
            [
                ("gt_motor", Detection(bbox=(490.0, y + 20.0, 560.0, y + 105.0), confidence=0.88, class_id=6, class_name="motor")),
                ("gt_rider", Detection(bbox=(498.0, y, 552.0, y + 85.0), confidence=0.91, class_id=1, class_name="rider")),
            ]
        )
    scenarios.append(
        {
            "name": "bdd100k_rider_missing_helmet_strict",
            "signal": "GREEN",
            "require_explicit_ppe": True,
            "frames": frames_no_helmet,
            "expected": {("NO_HELMET_VIOLATION", "gt_rider")},
        }
    )

    # 8. Compliant rider WITH helmet + car WITH seatbelt (require_explicit_ppe=True -> NO violations)
    frames_ppe_ok: List[List[Tuple[str, Detection]]] = []
    for f in range(20):
        y = 210.0 + f * 4.0
        frames_ppe_ok.append(
            [
                ("gt_motor_ok", Detection(bbox=(490.0, y + 20.0, 560.0, y + 105.0), confidence=0.88, class_id=6, class_name="motor")),
                ("gt_rider_ok", Detection(bbox=(498.0, y, 552.0, y + 85.0), confidence=0.91, class_id=1, class_name="rider")),
                ("gt_helmet", Detection(bbox=(510.0, y, 540.0, y + 26.0), confidence=0.87, class_id=20, class_name="helmet")),
                ("gt_car_sb", Detection(bbox=(260.0, y, 360.0, y + 90.0), confidence=0.93, class_id=2, class_name="car")),
                ("gt_seatbelt", Detection(bbox=(290.0, y + 12.0, 330.0, y + 48.0), confidence=0.85, class_id=21, class_name="seatbelt")),
            ]
        )
    scenarios.append(
        {
            "name": "compliant_helmet_and_seatbelt_strict",
            "signal": "GREEN",
            "require_explicit_ppe": True,
            "frames": frames_ppe_ok,
            "expected": set(),
        }
    )

    return scenarios


def _match_track_id_switches(
    gt_items: Sequence[Tuple[str, Detection]],
    tracked: Sequence[Any],
    gt_last_tid: Dict[str, int],
) -> Tuple[int, Set[int], Dict[str, int]]:
    """Make one-to-one center matches and count identity changes across frames."""
    switches = 0
    seen_tids: Set[int] = set()
    candidates: List[Tuple[float, str, int]] = []
    for gt_key, det in gt_items:
        gx = (det.bbox[0] + det.bbox[2]) * 0.5
        gy = (det.bbox[1] + det.bbox[3]) * 0.5
        for tr in tracked:
            if tr.class_name != det.class_name:
                continue
            dist = float(np.hypot(tr.center[0] - gx, tr.center[1] - gy))
            if dist < 40.0:
                candidates.append((dist, gt_key, tr.track_id))

    gt_to_tid: Dict[str, int] = {}
    assigned_tids: Set[int] = set()
    for _, gt_key, track_id in sorted(candidates):
        if gt_key in gt_to_tid or track_id in assigned_tids:
            continue
        gt_to_tid[gt_key] = track_id
        assigned_tids.add(track_id)
        seen_tids.add(track_id)
        prev_tid = gt_last_tid.get(gt_key)
        if prev_tid is not None and prev_tid != track_id:
            switches += 1
        gt_last_tid[gt_key] = track_id
    return switches, seen_tids, gt_to_tid


def run_benchmark(
    config_path: Optional[str] = None,
    scene_id: str = "intersection_cam_01",
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all sequential benchmark scenarios and compute Task 4 evaluation metrics."""
    scenarios = _build_benchmark_scenarios()
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    results: List[ScenarioResult] = []
    total_tp = total_fp = total_fn = 0
    total_switches = 0
    total_frames = 0
    total_track_s = 0.0
    total_rule_s = 0.0
    total_identity_matches = 0
    total_gt_identity_observations = 0

    for sc in scenarios:
        scene = load_scene_config(config_path=config_path, scene_id=scene_id)
        scene.traffic_light_state = sc["signal"]

        tracker = VehicleTracker(model_path=None, max_trajectory_len=30, conf_threshold=0.25)
        engine = SpatialRuleEngine(
            scene_config=scene,
            cooldown_frames=45,
            require_explicit_ppe=bool(sc["require_explicit_ppe"]),
        )

        detected_events: Set[Tuple[str, str]] = set()
        gt_last_tid: Dict[str, int] = {}
        observed_tids: Set[int] = set()
        sc_switches = 0
        sc_track_s = 0.0
        sc_rule_s = 0.0
        gt_keys: Set[str] = set()
        sc_identity_matches = 0
        sc_gt_identity_observations = 0

        for frame_id, frame_items in enumerate(sc["frames"]):
            for k, _ in frame_items:
                gt_keys.add(k)
            sc_gt_identity_observations += len(frame_items)
            dets = [d for _, d in frame_items]

            t0 = time.perf_counter()
            tracks = tracker.update_from_detections(dets, frame=dummy_frame, frame_id=frame_id)
            t1 = time.perf_counter()
            events = engine.evaluate(tracks, frame_id=frame_id, timestamp_sec=frame_id / 30.0)
            t2 = time.perf_counter()

            sc_track_s += (t1 - t0)
            sc_rule_s += (t2 - t1)

            sw, frame_tids, gt_to_tid = _match_track_id_switches(frame_items, tracks, gt_last_tid)
            sc_switches += sw
            observed_tids.update(frame_tids)
            sc_identity_matches += len(gt_to_tid)
            tid_to_gt = {track_id: gt_key for gt_key, track_id in gt_to_tid.items()}
            for ev in events:
                gt_key = tid_to_gt.get(ev.track_id)
                if gt_key is None:
                    gt_key = f"unmatched-track-{ev.track_id}-frame-{frame_id}"
                detected_events.add((ev.violation_type, gt_key))

        expected: Set[Tuple[str, str]] = sc["expected"]
        tp = len(detected_events & expected)
        fp = len(detected_events - expected)
        fn = len(expected - detected_events)

        n_frames = len(sc["frames"])
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_switches += sc_switches
        total_frames += n_frames
        total_track_s += sc_track_s
        total_rule_s += sc_rule_s
        total_identity_matches += sc_identity_matches
        total_gt_identity_observations += sc_gt_identity_observations

        results.append(
            ScenarioResult(
                name=sc["name"],
                frames=n_frames,
                expected_violations=sorted(f"{kind}@{gt_key}" for kind, gt_key in expected),
                detected_violations=sorted(f"{kind}@{gt_key}" for kind, gt_key in detected_events),
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                gt_identities=len(gt_keys),
                observed_track_ids=len(observed_tids),
                id_switches=sc_switches,
                gt_identity_observations=sc_gt_identity_observations,
                matched_gt_identity_observations=sc_identity_matches,
                avg_track_ms=round((sc_track_s / n_frames) * 1000.0, 3),
                avg_rule_ms=round((sc_rule_s / n_frames) * 1000.0, 3),
            )
        )

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    total_time = total_track_s + total_rule_s

    report = {
        "mode": "benchmark",
        "evaluation_scope": "synthetic_behavioral_benchmark_only",
        "data_source": "Generated synthetic detections; not a real-world accuracy evaluation.",
        "scene_id": scene_id,
        "total_scenarios": len(results),
        "total_frames": total_frames,
        "metrics": {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "total_id_switches": total_switches,
            "matched_gt_identity_observations": total_identity_matches,
            "gt_identity_observations": total_gt_identity_observations,
            "unmatched_gt_identity_observations": (
                total_gt_identity_observations - total_identity_matches
            ),
            "identity_match_rate": round(
                total_identity_matches / total_gt_identity_observations, 4
            )
            if total_gt_identity_observations
            else 1.0,
            "avg_track_ms": round((total_track_s / max(1, total_frames)) * 1000.0, 3),
            "avg_rule_ms": round((total_rule_s / max(1, total_frames)) * 1000.0, 3),
            "task4_fps": round(total_frames / total_time, 1) if total_time > 0 else 0.0,
        },
        "scenarios": [asdict(r) for r in results],
    }

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def evaluate_video(
    source: str,
    weights: str = "yolov8n.pt",
    config_path: Optional[str] = None,
    scene_id: Optional[str] = None,
    signal_override: Optional[str] = None,
    max_frames: Optional[int] = None,
    condition: str = "default",
    require_explicit_ppe: bool = False,
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure end-to-end YOLO + ByteTrack + SpatialRuleEngine latency/FPS on a video."""
    scene = load_scene_config(config_path=config_path, scene_id=scene_id)
    if signal_override:
        scene.traffic_light_state = signal_override.upper()

    classes = None if weights != "yolov8n.pt" else DEFAULT_COCO_TRAFFIC_CLASSES
    tracker = VehicleTracker(model_path=weights, tracker_config="bytetrack.yaml", classes=classes)
    engine = SpatialRuleEngine(scene_config=scene, require_explicit_ppe=require_explicit_ppe)

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames_processed = 0
    total_track_s = 0.0
    total_rule_s = 0.0
    unique_track_ids: Set[int] = set()
    track_lengths: Dict[int, int] = {}
    conf_sum = 0.0
    total_track_observations = 0
    violation_counts: Dict[str, int] = {}
    adapted = False

    try:
        while True:
            if max_frames is not None and frames_processed >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if not adapted:
                h, w = frame.shape[:2]
                engine.adapt_to_frame(w, h)
                adapted = True

            t0 = time.perf_counter()
            tracks = tracker.track_frame(frame, frame_id=frames_processed)
            t1 = time.perf_counter()
            events = engine.evaluate(tracks, frame_id=frames_processed, timestamp_sec=frames_processed / fps_src)
            t2 = time.perf_counter()

            total_track_s += (t1 - t0)
            total_rule_s += (t2 - t1)
            for tr in tracks:
                unique_track_ids.add(tr.track_id)
                track_lengths[tr.track_id] = max(track_lengths.get(tr.track_id, 0), tr.track_age)
                conf_sum += float(tr.confidence)
                total_track_observations += 1
            for ev in events:
                violation_counts[ev.violation_type] = violation_counts.get(ev.violation_type, 0) + 1

            frames_processed += 1
    finally:
        cap.release()

    total_s = total_track_s + total_rule_s
    avg_track_len = (
        sum(track_lengths.values()) / len(track_lengths) if track_lengths else 0.0
    )
    avg_conf = (conf_sum / total_track_observations) if total_track_observations > 0 else 0.0
    report = {
        "mode": "video",
        "condition": condition,
        "source": source,
        "weights": weights,
        "scene_id": engine.scene.scene_id,
        "frames_processed": frames_processed,
        "unique_track_ids": len(unique_track_ids),
        "total_track_observations": total_track_observations,
        "avg_track_length_frames": round(avg_track_len, 2),
        "avg_detection_confidence": round(avg_conf, 4),
        "violation_counts": violation_counts,
        "total_violations": sum(violation_counts.values()),
        "avg_detect_plus_track_ms": round((total_track_s / max(1, frames_processed)) * 1000.0, 3),
        "avg_rule_ms": round((total_rule_s / max(1, frames_processed)) * 1000.0, 3),
        "end_to_end_fps": round(frames_processed / total_s, 2) if total_s > 0 else 0.0,
    }

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def compare_night_enhancement(
    raw_source: str,
    enhanced_source: str,
    weights: str = "yolov8n.pt",
    config_path: Optional[str] = None,
    scene_id: Optional[str] = None,
    signal_override: Optional[str] = None,
    max_frames: Optional[int] = None,
    require_explicit_ppe: bool = False,
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare Task 4 tracking & rule output before vs after Task 5 night enhancement."""
    raw_report = evaluate_video(
        source=raw_source,
        weights=weights,
        config_path=config_path,
        scene_id=scene_id,
        signal_override=signal_override,
        max_frames=max_frames,
        condition="night_raw",
        require_explicit_ppe=require_explicit_ppe,
        output_json=None,
    )
    enh_report = evaluate_video(
        source=enhanced_source,
        weights=weights,
        config_path=config_path,
        scene_id=scene_id,
        signal_override=signal_override,
        max_frames=max_frames,
        condition="night_enhanced",
        require_explicit_ppe=require_explicit_ppe,
        output_json=None,
    )

    report = {
        "mode": "compare",
        "weights": weights,
        "scene_id": raw_report["scene_id"],
        "night_raw": raw_report,
        "night_enhanced": enh_report,
        "delta": {
            "unique_track_ids": enh_report["unique_track_ids"] - raw_report["unique_track_ids"],
            "total_track_observations": (
                enh_report["total_track_observations"] - raw_report["total_track_observations"]
            ),
            "avg_track_length_frames": round(
                enh_report["avg_track_length_frames"] - raw_report["avg_track_length_frames"], 2
            ),
            "avg_detection_confidence": round(
                enh_report["avg_detection_confidence"] - raw_report["avg_detection_confidence"], 4
            ),
            "total_violations": enh_report["total_violations"] - raw_report["total_violations"],
            "end_to_end_fps": round(
                enh_report["end_to_end_fps"] - raw_report["end_to_end_fps"], 2
            ),
        },
    }

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 4 Evaluation & Benchmark Runner")
    parser.add_argument("--mode", choices=["benchmark", "video", "compare"], default="benchmark")
    parser.add_argument("--source", default=None, help="Video path or webcam index for --mode video/compare")
    parser.add_argument("--enhanced-source", default=None, help="Task 5 night-enhanced video for --mode compare")
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLO weights path (or Task 3 best.pt)")
    parser.add_argument("--config", default=None, help="Optional path to scene_config.json")
    parser.add_argument("--scene", default="intersection_cam_01", help="Scene ID in scene_config.json")
    parser.add_argument("--signal", default=None, choices=["RED", "YELLOW", "GREEN"])
    parser.add_argument("--condition", default="default", help="Condition label (e.g. day, night_raw, night_enhanced)")
    parser.add_argument("--require-explicit-ppe", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--output-json", default="outputs/task4_eval_metrics.json")
    args = parser.parse_args()

    if args.mode == "benchmark":
        report = run_benchmark(config_path=args.config, scene_id=args.scene, output_json=args.output_json)
    elif args.mode == "video":
        if not args.source:
            parser.error("--source is required when --mode video is selected")
        report = evaluate_video(
            source=args.source,
            weights=args.weights,
            config_path=args.config,
            scene_id=args.scene,
            signal_override=args.signal,
            max_frames=args.max_frames,
            condition=args.condition,
            require_explicit_ppe=args.require_explicit_ppe,
            output_json=args.output_json,
        )
    else:
        if not args.source or not args.enhanced_source:
            parser.error("--source and --enhanced-source are required when --mode compare is selected")
        report = compare_night_enhancement(
            raw_source=args.source,
            enhanced_source=args.enhanced_source,
            weights=args.weights,
            config_path=args.config,
            scene_id=args.scene,
            signal_override=args.signal,
            max_frames=args.max_frames,
            require_explicit_ppe=args.require_explicit_ppe,
            output_json=args.output_json,
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
