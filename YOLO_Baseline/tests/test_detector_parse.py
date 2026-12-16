"""Detector parsing tests using fake boxes (no ultralytics needed)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task3_yolo.detector import Detection, YOLODetector, parse_result


class FakeArray:
    """Mimics a torch tensor's tolist() for the parser."""

    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class FakeBoxes:
    def __init__(self):
        self.xyxy = FakeArray([[10.0, 20.0, 110.0, 220.0],
                               [0.0, 0.0, 50.0, 50.0]])
        self.conf = FakeArray([0.91, 0.55])
        self.cls = FakeArray([0.0, 5.0])


class FakeResult:
    names = {0: "car", 5: "helmet"}
    boxes = FakeBoxes()


class FakeModel:
    names = {0: "car", 5: "helmet"}

    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        return [FakeResult()]


class TestDetectorParse(unittest.TestCase):
    def test_parse_result_with_fake_boxes(self):
        detections = parse_result(FakeResult())
        self.assertEqual(len(detections), 2)
        first = detections[0]
        self.assertEqual(first.class_id, 0)
        self.assertEqual(first.class_name, "car")
        self.assertAlmostEqual(first.confidence, 0.91)
        self.assertEqual(first.xyxy, (10.0, 20.0, 110.0, 220.0))
        self.assertEqual(detections[1].class_name, "helmet")

    def test_detection_helpers(self):
        detection = Detection(
            class_id=0, class_name="car", confidence=0.9,
            xyxy=(10.0, 20.0, 110.0, 220.0),
        )
        self.assertEqual(detection.center, (60.0, 120.0))
        self.assertEqual(detection.width, 100.0)
        self.assertEqual(detection.height, 200.0)
        as_dict = detection.to_dict()
        self.assertEqual(as_dict["class_name"], "car")
        self.assertEqual(as_dict["center"], [60.0, 120.0])

    def test_detector_with_injected_fake_model(self):
        model = FakeModel()
        detector = YOLODetector(weights="best.pt", model=model, conf=0.3)
        detections = detector.detect("frame-or-image-path")
        self.assertEqual(len(detections), 2)
        self.assertEqual(model.last_kwargs["conf"], 0.3)
        self.assertEqual(
            model.last_kwargs["source"], "frame-or-image-path"
        )

    def test_empty_result(self):
        class EmptyResult:
            names = {}
            boxes = None

        self.assertEqual(parse_result(EmptyResult()), [])


if __name__ == "__main__":
    unittest.main()
