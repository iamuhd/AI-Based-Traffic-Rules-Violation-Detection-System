"""Tests for the folder-based image detection demo."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.detection_demo import select_input_images


class TestDetectionDemo(unittest.TestCase):
    def test_selects_all_images_in_case_insensitive_order(self):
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

    def test_selects_a_single_image_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image = root / "one.jpg"
            image.touch()

            self.assertEqual(select_input_images(image), [image])

    def test_empty_folder_has_clear_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "No supported images"):
                select_input_images(Path(temp_dir))

    def test_unsupported_single_file_has_clear_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "notes.txt"
            path.touch()

            with self.assertRaisesRegex(ValueError, "Unsupported image"):
                select_input_images(path)


if __name__ == "__main__":
    unittest.main()
