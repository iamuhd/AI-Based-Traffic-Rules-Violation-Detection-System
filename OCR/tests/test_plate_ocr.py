import unittest
import tempfile
from pathlib import Path
from zipfile import ZipFile

from plate_ocr.pipeline import PlateRead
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
        voter.add(7, PlateRead("ABC123", 0.7, False, "first"))
        voter.add(7, PlateRead("XYZ999", 0.9, False, "other"))
        voter.add(7, PlateRead("ABC123", 0.8, False, "best"))

        self.assertEqual(voter.result(7), ("ABC123", 0.75, False))
        self.assertEqual(voter.crops[7]["ABC123"][1], "best")

    def test_rejects_non_positive_vote_requirement(self):
        with self.assertRaises(ValueError):
            PlateVoter(min_votes=0)

    def test_vote_crop_matches_the_selected_consensus_text(self):
        voter = PlateVoter(min_conf=0.6, min_votes=1)
        voter.add(7, PlateRead("ABC123", 0.7, False, "matching crop"))
        voter.add(7, PlateRead("XYZ999", 0.9, False, "different text crop"))

        text, _, _ = voter.result(7)

        self.assertEqual(text, "XYZ999")
        self.assertEqual(voter.crops[7][text][1], "different text crop")

    def test_unreadable_detected_plate_is_retained_as_uncertain(self):
        voter = PlateVoter(min_conf=0.6, min_votes=1)
        voter.add(7, PlateRead("", 0.0, True, "unreadable crop"))

        self.assertEqual(voter.result(7), ("", 0.0, True))
        self.assertEqual(voter.crops[7][""][1], "unreadable crop")


class InputValidationTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
