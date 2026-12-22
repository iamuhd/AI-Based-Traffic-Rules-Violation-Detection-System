"""Tests for the folder-based five-image supervisor demo."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.supervisor_demo import select_input_images


class TestSupervisorDemo(unittest.TestCase):
    def test_selects_first_five_images_in_case_insensitive_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name in (
                "E.jpg", "c.PNG", "a.jpeg", "d.webp", "b.jpg",
                "f.txt", "folder",
            ):
                path = root / name
                if name != "folder":
                    path.touch()
                else:
                    path.mkdir()

            selected = select_input_images(root)

            self.assertEqual(
                [path.name for path in selected],
                ["a.jpeg", "b.jpg", "c.PNG", "d.webp", "E.jpg"],
            )

    def test_requires_requested_number_of_images(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "one.jpg").touch()

            with self.assertRaisesRegex(ValueError, "Need at least 5"):
                select_input_images(root)

    def test_rejects_non_positive_image_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "at least 1"):
                select_input_images(Path(temp_dir), limit=0)


if __name__ == "__main__":
    unittest.main()
