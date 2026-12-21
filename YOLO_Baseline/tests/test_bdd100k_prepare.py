"""Tests for BDD100K preparation + two-place (train/test) layout."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_bdd100k import CLASSES, convert_objects
from task3_yolo.dataset_check import check_dataset


def write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class TestBDD100KPrepare(unittest.TestCase):
    def test_classes_order_and_no_helmet(self):
        self.assertEqual(
            CLASSES,
            ["person", "rider", "car", "truck", "bus", "train",
             "motor", "bike", "traffic light", "traffic sign"],
        )
        self.assertNotIn("helmet", CLASSES)

    def test_convert_objects_drops_polygons_and_zero_boxes(self):
        objects = [
            {"category": "car",
             "box2d": {"x1": 0, "y1": 0, "x2": 640, "y2": 360}},
            {"category": "lane/single white",
             "poly2d": [{"vertices": [[0, 0], [1, 1]]}]},
            {"category": "person",
             "box2d": {"x1": 100, "y1": 100, "x2": 100, "y2": 200}},
            {"category": "traffic light",
             "box2d": {"x1": 1270, "y1": 700, "x2": 1400, "y2": 800}},
        ]
        lines, counts = convert_objects(objects)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], "2 0.250000 0.250000 0.500000 0.500000")
        self.assertEqual(counts["car"], 1)
        self.assertEqual(counts["traffic light"], 1)
        # clipped box stays inside [0, 1]
        values = [float(v) for v in lines[1].split()[1:]]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))

    def test_two_place_train_test_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "classes.txt", "car\nperson\n")
            for split in ("train", "test"):
                write(root / split / "images" / "a.jpg", "fake")
                write(root / split / "labels" / "a.txt",
                      "0 0.5 0.5 0.2 0.2\n")
            report = check_dataset(root=root)
            self.assertTrue(report.ok, report.summary())
            self.assertEqual(report.splits["train"].images, 1)
            self.assertEqual(report.splits["test"].images, 1)
            self.assertTrue(
                any("Two-place" in w for w in report.warnings))

    def test_val_equals_test_not_double_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(
                root / "data.yaml",
                "path: .\ntrain: train/images\nval: test/images\n"
                "test: test/images\nnames: [car, person]\n",
            )
            for split in ("train", "test"):
                write(root / split / "images" / "a.jpg", "fake")
                write(root / split / "labels" / "a.txt",
                      "0 0.5 0.5 0.2 0.2\n")
            report = check_dataset(root=root)
            self.assertTrue(report.ok, report.summary())
            self.assertEqual(report.class_counts["car"], 2)  # not 3
            self.assertEqual(report.splits["val"].images, 1)
            self.assertEqual(report.splits["test"].images, 1)


if __name__ == "__main__":
    unittest.main()
