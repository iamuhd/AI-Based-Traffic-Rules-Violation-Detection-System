"""Tests for the dataset checker. Run: python -m unittest discover -s tests -v"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task3_yolo.dataset_check import check_dataset, generate_data_yaml


def write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_layout_a(root: Path, names_yaml: str) -> None:
    write(root / "data.yaml", names_yaml)
    for split in ("train", "val", "test"):
        write(root / "images" / split / "img1.jpg", "fake-image")
        write(root / "labels" / split / "img1.txt",
              "0 0.5 0.5 0.4 0.3\n1 0.2 0.2 0.1 0.1\n")


class TestDatasetCheck(unittest.TestCase):
    def test_valid_layout_a_list_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_layout_a(
                root,
                "path: .\ntrain: images/train\nval: images/val\n"
                "test: images/test\nnames: [car, helmet]\n",
            )
            report = check_dataset(root=root)
            self.assertTrue(report.ok, report.summary())
            self.assertEqual(report.class_names, ["car", "helmet"])
            self.assertEqual(report.splits["train"].images, 1)
            self.assertEqual(report.splits["train"].instances, 2)
            self.assertEqual(report.class_counts["car"], 3)

    def test_valid_layout_b_dict_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(
                root / "data.yaml",
                "train: ../train/images\nval: ../valid/images\n"
                "test: ../test/images\nnames:\n  0: car\n  1: helmet\n",
            )
            # Roboflow yaml paths are relative to the yaml's parent folder
            # convention (../train/images); emulate with a subfolder yaml.
            (root / "data.yaml").unlink()
            write(
                root / "export" / "data.yaml",
                "train: ../train/images\nval: ../valid/images\n"
                "test: ../test/images\nnames:\n  0: car\n  1: helmet\n",
            )
            for split in ("train", "valid", "test"):
                write(root / split / "images" / "a.jpg", "fake")
                write(root / split / "labels" / "a.txt",
                      "1 0.5 0.5 0.2 0.2\n")
            report = check_dataset(data_yaml=root / "export" / "data.yaml")
            self.assertTrue(report.ok, report.summary())
            self.assertEqual(report.class_names, ["car", "helmet"])
            self.assertEqual(report.splits["val"].images, 1)

    def test_invalid_label_lines_are_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_layout_a(
                root,
                "path: .\ntrain: images/train\nval: images/val\n"
                "test: images/test\nnames: [car, helmet]\n",
            )
            write(root / "labels" / "train" / "img1.txt",
                  "0 0.5 0.5 0.4\n"          # only 4 values
                  "5 0.5 0.5 0.4 0.3\n"      # class id out of range
                  "0 1.5 0.5 0.4 0.3\n"      # coordinate > 1
                  "0 0.5 0.5 0 0.3\n")       # width = 0
            report = check_dataset(root=root)
            self.assertFalse(report.ok)
            self.assertGreaterEqual(len(report.errors), 4)

    def test_missing_dataset_is_clean_error_not_exception(self):
        report = check_dataset(root="/nonexistent/dataset1")
        self.assertFalse(report.ok)
        self.assertTrue(any("does not exist" in e for e in report.errors))

    def test_empty_placeholder_is_clean_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "README_PLACEHOLDER.txt", "placeholder")
            report = check_dataset(root=root)
            self.assertFalse(report.ok)
            self.assertTrue(report.errors)

    def test_unknown_classes_are_not_invented(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                write(root / "images" / split / "a.jpg", "fake")
                write(root / "labels" / split / "a.txt",
                      "0 0.5 0.5 0.2 0.2\n")
            report = check_dataset(root=root)
            self.assertFalse(report.ok)
            self.assertTrue(
                any("Class names are unknown" in e for e in report.errors)
            )
            with self.assertRaises(ValueError):
                generate_data_yaml(root)

    def test_generate_yaml_from_classes_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "classes.txt", "car\nhelmet\n")
            for split in ("train", "val", "test"):
                write(root / "images" / split / "a.jpg", "fake")
                write(root / "labels" / split / "a.txt",
                      "0 0.5 0.5 0.2 0.2\n")
            yaml_path = generate_data_yaml(root)
            self.assertTrue(yaml_path.is_file())
            report = check_dataset(root=root)
            self.assertTrue(report.ok, report.summary())

    def test_missing_label_is_warning_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_layout_a(
                root,
                "path: .\ntrain: images/train\nval: images/val\n"
                "test: images/test\nnames: [car, helmet]\n",
            )
            write(root / "images" / "train" / "background.jpg", "fake")
            report = check_dataset(root=root)
            self.assertTrue(report.ok, report.summary())
            self.assertEqual(report.splits["train"].missing_labels, 1)
            self.assertTrue(report.warnings)


if __name__ == "__main__":
    unittest.main()
