import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from plate_ocr.pipeline import PlatePipeline, PlateRead
from plate_ocr.recognition import clean_text, is_plausible
from plate_ocr.train import _extract_dataset
from plate_ocr.voting import PlateVoter
from plate_ocr.video import run_video


def ocr_item(x1, y1, x2, y2, text, confidence):
    return ([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], text, confidence)


class PlateRecognitionTests(unittest.TestCase):
    def test_clean_text_joins_rows_and_ignores_region_header(self):
        results = [
            ocr_item(10, 30, 60, 42, "1234", 0.8),
            ocr_item(10, 5, 65, 17, "PUNJAB", 0.9),
            ocr_item(10, 5, 50, 17, "ABC", 0.6),
        ]

        text, confidence = clean_text(results)

        self.assertEqual(text, "ABC1234")
        self.assertAlmostEqual(confidence, (3 * 0.6 + 4 * 0.8) / 7)

    def test_empty_ocr_result_is_explicitly_empty(self):
        self.assertEqual(clean_text([]), ("", 0.0))
        self.assertFalse(is_plausible(""))


class PlateVoterTests(unittest.TestCase):
    def test_requires_enough_votes_even_when_one_read_is_confident(self):
        voter = PlateVoter(min_conf=0.6, min_votes=2)
        voter.add(7, PlateRead("ABC123", 0.95, False, object()))

        self.assertEqual(voter.result(7), ("ABC123", 0.95, True))

    def test_selects_consensus_and_marks_repeated_read_certain(self):
        voter = PlateVoter(min_conf=0.6, min_votes=2)
        voter.add(7, PlateRead("ABC123", 0.7, False, "first", 0.8))
        voter.add(7, PlateRead("XYZ999", 0.9, False, "other", 0.9))
        voter.add(7, PlateRead("ABC123", 0.8, False, "best", 0.85))

        self.assertEqual(voter.result(7), ("ABC123", 0.75, False))
        self.assertEqual(voter.crops[7]["ABC123"][1], "best")

    def test_rejects_non_positive_vote_requirement(self):
        with self.assertRaises(ValueError):
            PlateVoter(min_votes=0)

    def test_vote_crop_matches_the_selected_consensus_text(self):
        voter = PlateVoter(min_conf=0.6, min_votes=1)
        voter.add(7, PlateRead("ABC123", 0.7, False, "matching crop", 0.8))
        voter.add(
            7, PlateRead("XYZ999", 0.9, False, "different text crop", 0.9)
        )

        text, _, _ = voter.result(7)

        self.assertEqual(text, "XYZ999")
        self.assertEqual(voter.crops[7][text][1], "different text crop")

    def test_unreadable_detected_plate_is_retained_as_uncertain(self):
        voter = PlateVoter(min_conf=0.6, min_votes=1)
        voter.add(
            7,
            PlateRead(
                "",
                0.0,
                True,
                "unreadable crop",
                0.85,
                frame_number=12,
                timestamp_ms=400.0,
                uncertainty_reasons=("unreadable",),
            ),
        )

        self.assertEqual(voter.result(7), ("", 0.0, True))
        self.assertEqual(voter.crops[7][""][1], "unreadable crop")
        details = voter.result_details(7)
        self.assertEqual(
            details.uncertainty_reasons, ("unreadable", "low_confidence")
        )
        self.assertEqual(details.detector_confidence, 0.85)
        self.assertEqual(details.frame_number, 12)
        self.assertEqual(details.timestamp_ms, 400.0)


class InputValidationTests(unittest.TestCase):
    def test_pipeline_confidence_thresholds_must_be_in_range(self):
        with self.assertRaisesRegex(ValueError, "must be between 0 and 1"):
            PlatePipeline("plate.pt", min_conf=1.1)

    def test_dataset_zip_rejects_paths_outside_extraction_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive = root / "bad.zip"
            destination = root / "dataset"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("../escaped.txt", "unsafe")

            with self.assertRaisesRegex(ValueError, "Unsafe dataset archive path"):
                _extract_dataset(archive, destination)
            self.assertFalse((root / "escaped.txt").exists())

    def test_video_sampling_interval_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "every must be at least 1"):
            run_video("traffic.mp4", "plate.pt", every=0)

    def test_video_csv_includes_selected_read_provenance(self):
        class Capture:
            def __init__(self, _source):
                self.frame_number = 0

            def isOpened(self):
                return True

            def get(self, property_id):
                if property_id == 1:
                    return 10.0
                return self.frame_number * 100.0

            def read(self):
                self.frame_number += 1
                return (True, object()) if self.frame_number <= 3 else (False, None)

            def release(self):
                pass

        class FakeCV2:
            CAP_PROP_FPS = 1
            CAP_PROP_POS_MSEC = 2
            VideoCapture = Capture

            @staticmethod
            def imwrite(_path, _crop):
                return True

        class Ids:
            def int(self):
                return self

            def tolist(self):
                return [42]

        class VehicleModel:
            def track(self, *_args, **_kwargs):
                boxes = SimpleNamespace(id=Ids(), xyxy=SimpleNamespace(
                    tolist=lambda: [[0, 0, 20, 20]]
                ))
                return [SimpleNamespace(boxes=boxes)]

        class FakeYOLO:
            def __init__(self, _model):
                self.model = VehicleModel()

            def track(self, *args, **kwargs):
                return self.model.track(*args, **kwargs)

        class FakePlatePipeline:
            min_conf = 0.6

            def __init__(self, *_args, **_kwargs):
                self.read_number = 0

            def read_plate(self, _frame, _box, frame_number, timestamp_ms):
                self.read_number += 1
                confidence = 0.6 + self.read_number / 10
                return PlateRead(
                    "ABC123",
                    confidence,
                    False,
                    "crop",
                    0.88,
                    frame_number,
                    timestamp_ms,
                )

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.dict(
                "sys.modules",
                {
                    "cv2": FakeCV2,
                    "ultralytics": SimpleNamespace(YOLO=FakeYOLO),
                },
            ), patch("plate_ocr.video.PlatePipeline", FakePlatePipeline):
                csv_path = run_video(
                    "traffic.mp4",
                    "plate.pt",
                    out_dir=temporary_directory,
                    every=1,
                )

            with csv_path.open(newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["vehicle_id"], "42")
            self.assertEqual(row["plate_text"], "ABC123")
            self.assertEqual(row["frame_number"], "3")
            self.assertEqual(row["timestamp_ms"], "300.0")
            self.assertEqual(row["detector_confidence"], "0.8800")
            self.assertEqual(row["uncertain"], "False")


if __name__ == "__main__":
    unittest.main()
