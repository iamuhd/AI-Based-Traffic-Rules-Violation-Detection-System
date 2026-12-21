"""Task 4: ByteTrack Integration & Spatial Rule Stubs.

Provides multi-object vehicle tracking (via Ultralytics ByteTrack) with
rolling center-point trajectory history and modular spatial violation rules
for integration between Task 3 (Object Detection) and Task 7 (Violation Logging).
"""

from .spatial_rules import (
    RULE_VERSION,
    LaneConfig,
    RestrictedZoneConfig,
    SceneConfig,
    SpatialRuleEngine,
    StopLineConfig,
    ViolationEvent,
    check_polygon_boundary_violation,
    check_rider_safety_compliance,
    check_stop_line_crossing,
    check_wrong_way_driving,
    load_scene_config,
)
from .tracker import (
    DEFAULT_BDD100K_TRAFFIC_CLASSES,
    DEFAULT_COCO_TRAFFIC_CLASSES,
    Detection,
    TrackedObject,
    VehicleTracker,
)

__all__ = [
    "RULE_VERSION",
    "DEFAULT_BDD100K_TRAFFIC_CLASSES",
    "DEFAULT_COCO_TRAFFIC_CLASSES",
    "Detection",
    "TrackedObject",
    "VehicleTracker",
    "LaneConfig",
    "RestrictedZoneConfig",
    "SceneConfig",
    "SpatialRuleEngine",
    "StopLineConfig",
    "ViolationEvent",
    "check_polygon_boundary_violation",
    "check_rider_safety_compliance",
    "check_stop_line_crossing",
    "check_wrong_way_driving",
    "load_scene_config",
]
