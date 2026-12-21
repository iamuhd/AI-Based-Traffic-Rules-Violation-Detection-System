"""Unit and integration tests for Task 4 (ByteTrack + Spatial Rules)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tracking_and_rules import (  # noqa: E402
    Detection,
    LaneConfig,
    SceneConfig,
    SpatialRuleEngine,
    StopLineConfig,
    TrackedObject,
    VehicleTracker,
    check_polygon_boundary_violation,
    check_rider_safety_compliance,
    check_stop_line_crossing,
    check_wrong_way_driving,
    load_scene_config,
)


def test_load_scene_config_and_scaling():
    scene = load_scene_config(scene_id="intersection_cam_01")
    assert scene.scene_id == "intersection_cam_01"
    assert scene.reference_resolution == (1280, 720)
    assert len(scene.stop_lines) == 1
    assert len(scene.lanes) == 3
    assert len(scene.restricted_zones) == 2

    scaled = scene.scaled_to(640, 360)
    assert scaled.reference_resolution == (640, 360)
    assert scaled.stop_lines[0].p1 == (110.0, 240.0)
    assert scaled.stop_lines[0].p2 == (320.0, 240.0)

    diagonal = SceneConfig(
        scene_id="diagonal",
        description="",
        reference_resolution=(100, 100),
        stop_lines=[
            StopLineConfig(
                id="diagonal_line",
                p1=(10.0, 50.0),
                p2=(90.0, 50.0),
                crossing_direction=(1.0, 1.0),
            )
        ],
        lanes=[
            LaneConfig(
                id="diagonal_lane",
                name="Diagonal",
                polygon_coords=((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)),
                allowed_direction=(1.0, 1.0),
            )
        ],
    ).scaled_to(200, 100)
    assert diagonal.lanes[0].allowed_direction == (2.0, 1.0)
    assert diagonal.stop_lines[0].crossing_direction == (2.0, 1.0)


def test_invalid_scene_and_detection_inputs_are_rejected():
    with pytest.raises(ValueError, match="traffic-light state"):
        SceneConfig(
            scene_id="bad_signal",
            description="",
            reference_resolution=(100, 100),
            traffic_light_state="AMBER",
        )

    with pytest.raises(ValueError, match="zero vector"):
        LaneConfig(
            id="bad_lane",
            name="Bad lane",
            polygon_coords=((0.0, 0.0), (100.0, 0.0), (100.0, 100.0)),
            allowed_direction=(0.0, 0.0),
        )

    with pytest.raises(ValueError, match="positive area"):
        Detection(bbox=(10.0, 10.0, 10.0, 20.0), confidence=0.9, class_id=2)

    engine = SpatialRuleEngine(load_scene_config(scene_id="intersection_cam_01"))
    with pytest.raises(ValueError, match="traffic-light state"):
        engine.set_traffic_light_state("AMBER")


def test_stop_line_crossing_red_vs_green():
    scene = load_scene_config(scene_id="intersection_cam_01")
    track = TrackedObject(
        track_id=10,
        class_id=2,
        class_name="car",
        confidence=0.92,
        bbox=(280.0, 445.0, 360.0, 525.0),
        center=(320.0, 485.0),
        trajectory=((320.0, 470.0), (320.0, 485.0)),
    )

    red_events = check_stop_line_crossing(
        track=track,
        stop_lines=scene.stop_lines,
        traffic_light_state="RED",
        frame_id=42,
        timestamp_sec=1.4,
        scene_id=scene.scene_id,
    )
    assert len(red_events) == 1
    assert red_events[0].violation_type == "RED_LIGHT_VIOLATION"
    assert red_events[0].track_id == 10

    green_events = check_stop_line_crossing(
        track=track,
        stop_lines=scene.stop_lines,
        traffic_light_state="GREEN",
    )
    assert green_events == []

    person = TrackedObject(
        track_id=11,
        class_id=0,
        class_name="person",
        confidence=0.9,
        bbox=(280.0, 445.0, 360.0, 525.0),
        center=(320.0, 485.0),
        trajectory=((320.0, 470.0), (320.0, 485.0)),
    )
    assert check_stop_line_crossing(
        person,
        scene.stop_lines,
        traffic_light_state="RED",
    ) == []


def test_wrong_way_driving_detection():
    scene = load_scene_config(scene_id="intersection_cam_01")
    # Northbound lane has allowed_direction=[0, -1]; moving +y is wrong way
    wrong_way_track = TrackedObject(
        track_id=7,
        class_id=2,
        class_name="car",
        confidence=0.88,
        bbox=(780.0, 320.0, 860.0, 400.0),
        center=(820.0, 360.0),
        trajectory=((820.0, 300.0), (820.0, 330.0), (820.0, 360.0)),
    )
    events = check_wrong_way_driving(wrong_way_track, scene.lanes)
    assert len(events) == 1
    assert events[0].violation_type == "WRONG_WAY_DRIVING"

    # Moving -y in Northbound lane is compliant
    ok_track = TrackedObject(
        track_id=8,
        class_id=2,
        class_name="car",
        confidence=0.90,
        bbox=(780.0, 260.0, 860.0, 340.0),
        center=(820.0, 300.0),
        trajectory=((820.0, 360.0), (820.0, 330.0), (820.0, 300.0)),
    )
    assert check_wrong_way_driving(ok_track, scene.lanes) == []

    pedestrian = TrackedObject(
        track_id=9,
        class_id=0,
        class_name="person",
        confidence=0.9,
        bbox=(780.0, 320.0, 860.0, 400.0),
        center=(820.0, 360.0),
        trajectory=((820.0, 300.0), (820.0, 330.0), (820.0, 360.0)),
    )
    assert check_wrong_way_driving(pedestrian, scene.lanes) == []


def test_polygon_boundary_violation():
    scene = load_scene_config(scene_id="intersection_cam_01")
    # Overlaps solid_divider_median [635..665, 180..680]
    straddling = TrackedObject(
        track_id=3,
        class_id=2,
        class_name="car",
        confidence=0.85,
        bbox=(610.0, 300.0, 690.0, 380.0),
        center=(650.0, 340.0),
        trajectory=((650.0, 340.0),),
    )
    events = check_polygon_boundary_violation(
        straddling,
        scene.restricted_zones,
        traffic_light_state="GREEN",
    )
    assert len(events) == 1
    assert events[0].violation_type == "LANE_BOUNDARY_VIOLATION"
    assert events[0].rule_id == "solid_divider_median"

    pedestrian = TrackedObject(
        track_id=4,
        class_id=0,
        class_name="person",
        confidence=0.85,
        bbox=(610.0, 300.0, 690.0, 380.0),
        center=(650.0, 340.0),
        trajectory=((650.0, 340.0),),
    )
    assert check_polygon_boundary_violation(
        pedestrian,
        scene.restricted_zones,
        traffic_light_state="GREEN",
    ) == []


def test_rider_helmet_and_seatbelt_association_stub():
    moto = TrackedObject(
        track_id=1,
        class_id=3,
        class_name="motorcycle",
        confidence=0.9,
        bbox=(500.0, 300.0, 580.0, 390.0),
        center=(540.0, 345.0),
        trajectory=((540.0, 345.0),),
    )
    rider = TrackedObject(
        track_id=2,
        class_id=0,
        class_name="person",
        confidence=0.92,
        bbox=(510.0, 260.0, 570.0, 360.0),
        center=(540.0, 310.0),
        trajectory=((540.0, 310.0),),
    )
    no_helmet = TrackedObject(
        track_id=3,
        class_id=99,
        class_name="no_helmet",
        confidence=0.81,
        bbox=(522.0, 262.0, 558.0, 295.0),
        center=(540.0, 278.5),
        trajectory=((540.0, 278.5),),
    )
    car = TrackedObject(
        track_id=4,
        class_id=2,
        class_name="car",
        confidence=0.95,
        bbox=(100.0, 200.0, 220.0, 310.0),
        center=(160.0, 255.0),
        trajectory=((160.0, 255.0),),
    )
    no_seatbelt = TrackedObject(
        track_id=5,
        class_id=101,
        class_name="no_seatbelt",
        confidence=0.79,
        bbox=(120.0, 215.0, 170.0, 255.0),
        center=(145.0, 235.0),
        trajectory=((145.0, 235.0),),
    )

    events = check_rider_safety_compliance([moto, rider, no_helmet, car, no_seatbelt])
    vtypes = {e.violation_type for e in events}
    assert "NO_HELMET_VIOLATION" in vtypes
    assert "NO_SEATBELT_VIOLATION" in vtypes


def test_bytetracker_precomputed_detections_and_rule_engine():
    scene = load_scene_config(scene_id="intersection_cam_01")
    tracker = VehicleTracker(model_path=None, max_trajectory_len=10, conf_threshold=0.25)
    engine = SpatialRuleEngine(scene_config=scene, cooldown_frames=30)

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    collected = []

    # Simulate a car crossing the stop line on RED across 15 frames
    for f in range(15):
        y = 430.0 + f * 6.0
        dets = [Detection(bbox=(280.0, y, 360.0, y + 70.0), confidence=0.92, class_id=2, class_name="car")]
        tracks = tracker.update_from_detections(dets, frame=dummy_frame, frame_id=f)
        assert len(tracks) == 1
        assert len(tracks[0].trajectory) <= 10
        collected.extend(engine.evaluate(tracks, frame_id=f, timestamp_sec=f / 30.0))

    vtypes = {e.violation_type for e in collected}
    assert "RED_LIGHT_VIOLATION" in vtypes
    assert "STOP_LINE_ZONE_VIOLATION" in vtypes
    # Verify Task 7 JSON serialization & architecture metadata
    payload = collected[0].to_dict()
    assert set(
        [
            "event_id",
            "violation_type",
            "track_id",
            "frame_id",
            "bbox",
            "metadata",
            "rule_version",
            "scene_version",
            "candidate_status",
        ]
    ).issubset(payload.keys())
    assert payload["candidate_status"] == "pending_review"
    assert tracks[-1].track_age == 15
    assert tracks[-1].direction is not None and tracks[-1].direction[1] > 0.9


def test_task3_xyxy_schema_and_bdd100k_classes():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class FakeTask3Detection:
        class_id: int
        class_name: str
        confidence: float
        xyxy: tuple[float, float, float, float]

    tracker = VehicleTracker(model_path=None, max_trajectory_len=10)
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    task3_obj = FakeTask3Detection(class_id=6, class_name="motor", confidence=0.88, xyxy=(500.0, 250.0, 565.0, 330.0))
    task3_dict = {"class_id": 1, "class_name": "rider", "confidence": 0.91, "xyxy": [505.0, 225.0, 560.0, 315.0]}

    tracks = tracker.update_from_detections([task3_obj, task3_dict], frame=dummy_frame, frame_id=0)
    assert len(tracks) == 2
    events = check_rider_safety_compliance(tracks, require_explicit_ppe=True)
    assert any(e.violation_type == "NO_HELMET_VIOLATION" for e in events)


def test_consecutive_frame_dwell_filtering():
    scene = load_scene_config(scene_id="intersection_cam_01")
    engine = SpatialRuleEngine(scene_config=scene, require_explicit_ppe=True, min_consecutive_ppe_frames=3)
    rider = TrackedObject(
        track_id=50,
        class_id=1,
        class_name="rider",
        confidence=0.9,
        bbox=(500.0, 220.0, 560.0, 310.0),
        center=(530.0, 265.0),
        trajectory=((530.0, 265.0),),
    )
    # Frames 0 and 1 should not emit yet; frame 2 (3rd consecutive frame) emits
    assert engine.evaluate([rider], frame_id=0) == []
    assert engine.evaluate([rider], frame_id=1) == []
    f2_events = engine.evaluate([rider], frame_id=2)
    assert len(f2_events) == 1
    assert f2_events[0].violation_type == "NO_HELMET_VIOLATION"


def test_section4_evaluation_benchmark():
    from src.tracking_and_rules.evaluate import run_benchmark

    report = run_benchmark(scene_id="intersection_cam_01", output_json=None)
    metrics = report["metrics"]
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["total_id_switches"] == 0
    assert metrics["identity_match_rate"] == 1.0
    assert report["evaluation_scope"] == "synthetic_behavioral_benchmark_only"
    assert "not a real-world accuracy evaluation" in report["data_source"]
    assert report["scenarios"][1]["expected_violations"] == [
        "RED_LIGHT_VIOLATION@gt_red_car",
        "STOP_LINE_ZONE_VIOLATION@gt_red_car",
    ]


def test_synthetic_identity_matching_is_one_to_one_and_counts_switches():
    from src.tracking_and_rules.evaluate import _match_track_id_switches

    def detection(x):
        return Detection(bbox=(x, 20.0, x + 20.0, 40.0), confidence=0.9, class_id=2, class_name="car")

    def tracked(track_id, x):
        bbox = (x, 20.0, x + 20.0, 40.0)
        center = (x + 10.0, 30.0)
        return TrackedObject(
            track_id=track_id,
            class_id=2,
            class_name="car",
            confidence=0.9,
            bbox=bbox,
            center=center,
            trajectory=(center,),
        )

    gt = [("car_a", detection(0.0)), ("car_b", detection(5.0))]
    previous_ids = {}
    switches, _, assignment = _match_track_id_switches(
        gt,
        [tracked(1, 0.0), tracked(2, 5.0)],
        previous_ids,
    )
    assert switches == 0
    assert assignment == {"car_a": 1, "car_b": 2}

    switches, _, assignment = _match_track_id_switches(
        gt,
        [tracked(1, 5.0), tracked(2, 0.0)],
        previous_ids,
    )
    assert switches == 2
    assert assignment == {"car_a": 2, "car_b": 1}


def test_night_enhancement_compare_mode(tmp_path, monkeypatch):
    import cv2
    from src.tracking_and_rules.evaluate import compare_night_enhancement

    monkeypatch.setattr(VehicleTracker, "track_frame", lambda self, frame, frame_id=None: [])
    raw_path = tmp_path / "night_raw.mp4"
    enh_path = tmp_path / "night_enh.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for path in (raw_path, enh_path):
        writer = cv2.VideoWriter(str(path), fourcc, 15.0, (320, 240))
        for _ in range(5):
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
        writer.release()

    report = compare_night_enhancement(
        raw_source=str(raw_path),
        enhanced_source=str(enh_path),
        weights="yolov8n.pt",
        max_frames=5,
    )
    assert report["mode"] == "compare"
    assert report["night_raw"]["condition"] == "night_raw"
    assert report["night_enhanced"]["condition"] == "night_enhanced"
    assert "delta" in report
