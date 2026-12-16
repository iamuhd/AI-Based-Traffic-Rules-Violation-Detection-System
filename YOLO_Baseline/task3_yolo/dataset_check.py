"""Validate a YOLO-format object-detection dataset (Task 3 setup step).

Supported layouts
-----------------
A) Ultralytics style:
       dataset/images/train|val|test/*.jpg
       dataset/labels/train|val|test/*.txt
B) Roboflow export style:
       dataset/train|valid|test/images/*.jpg
       dataset/train|valid|test/labels/*.txt

Class names always come from the dataset itself (data.yaml ``names`` in list
or dict form, or classes.txt / obj.names). This module never invents class
names: if they are unknown it reports a clear error instead.

This is a *checker* only. Dataset curation and annotation are Task 2.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is in requirements.txt
    yaml = None  # type: ignore[assignment]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "test": "test"}
MAX_ERROR_EXAMPLES = 20


@dataclass
class SplitReport:
    name: str
    images: int = 0
    label_files: int = 0
    missing_labels: int = 0
    empty_labels: int = 0
    instances: int = 0


@dataclass
class DatasetReport:
    root: Path | None = None
    data_yaml: Path | None = None
    class_names: list[str] = field(default_factory=list)
    splits: dict[str, SplitReport] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root) if self.root else None,
            "data_yaml": str(self.data_yaml) if self.data_yaml else None,
            "class_names": self.class_names,
            "splits": {
                name: vars(split) for name, split in self.splits.items()
            },
            "class_counts": self.class_counts,
            "errors": self.errors,
            "warnings": self.warnings,
            "ok": self.ok,
        }

    def summary(self) -> str:
        lines = ["Dataset check"]
        if self.root:
            lines.append(f"  Folder   : {self.root}")
        lines.append(
            f"  data.yaml: {self.data_yaml if self.data_yaml else 'not found'}"
        )
        if self.class_names:
            lines.append(
                f"  Classes  : {len(self.class_names)} -> "
                + ", ".join(
                    f"{i}:{name}" for i, name in enumerate(self.class_names)
                )
            )
        else:
            lines.append("  Classes  : unknown")
        for name in ("train", "val", "test"):
            split = self.splits.get(name)
            if split:
                lines.append(
                    f"  {name:<5}    : {split.images} images, "
                    f"{split.label_files} label files, "
                    f"{split.instances} boxes, "
                    f"{split.missing_labels} missing labels, "
                    f"{split.empty_labels} empty labels"
                )
        if self.class_counts:
            lines.append(
                "  Boxes per class: "
                + ", ".join(
                    f"{name}={count}"
                    for name, count in sorted(self.class_counts.items())
                )
            )
        for warning in self.warnings:
            lines.append(f"  WARNING: {warning}")
        for error in self.errors:
            lines.append(f"  ERROR: {error}")
        lines.append(
            "  Result   : OK, dataset is ready for training."
            if self.ok
            else "  Result   : NOT ready - fix the ERRORs above first."
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# YAML / class-name helpers
# --------------------------------------------------------------------------

def _require_yaml() -> None:
    if yaml is None:
        raise RuntimeError(
            "PyYAML is not installed. Run: pip install -r requirements.txt"
        )


def _load_yaml(path: Path) -> dict[str, Any]:
    _require_yaml()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a YAML mapping.")
    return data


def normalize_class_names(names: Any) -> list[str]:
    """Accept YAML ``names`` as a list or as a {0: car, 1: bus} dict."""
    if isinstance(names, dict):
        items = sorted(names.items(), key=lambda kv: int(kv[0]))
        return [str(value) for _, value in items]
    if isinstance(names, (list, tuple)):
        return [str(value) for value in names]
    return []


def find_data_yaml(root: Path) -> Path | None:
    for candidate in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
        path = root / candidate
        if path.is_file():
            return path
    return None


def read_classes_file(root: Path) -> list[str]:
    for candidate in ("classes.txt", "obj.names", "names.txt"):
        path = root / candidate
        if path.is_file():
            return [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    return []


def detect_layout(root: Path) -> dict[str, Path]:
    """Return {split: images_dir} for layout A or B, whichever exists."""
    layout_a = {
        split: root / "images" / split for split in ("train", "val", "test")
    }
    if any(path.is_dir() for path in layout_a.values()):
        return {s: p for s, p in layout_a.items() if p.is_dir()}
    layout_b: dict[str, Path] = {}
    for folder, split in SPLIT_ALIASES.items():
        path = root / folder / "images"
        if path.is_dir() and split not in layout_b:
            layout_b[split] = path
    return layout_b


def labels_dir_for(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts)
    return images_dir.parent / "labels"


def generate_data_yaml(
    root: str | Path,
    output_path: str | Path | None = None,
    class_names: list[str] | None = None,
) -> Path:
    """Write a data.yaml with absolute paths for a known layout + classes."""
    _require_yaml()
    root = Path(root).expanduser().resolve()
    names = class_names or read_classes_file(root)
    if not names:
        raise ValueError(
            "Class names are unknown, so data.yaml cannot be generated. "
            "Add a classes.txt (one class name per line, in label-id order) "
            "to the dataset folder, or supply the dataset's own data.yaml. "
            "Class names must match the annotation exactly."
        )
    layout = detect_layout(root)
    if "train" not in layout or not ({"val", "test"} & layout.keys()):
        raise ValueError(
            f"Could not find train + val/test image folders under {root}. "
            "Expected images/train + images/val, train/images + "
            "valid/images, or a two-place train/images + test/images split."
        )
    # Two-place split (train + test, e.g. BDD100K baseline): val points at
    # the test place so Ultralytics training can run. Documented in the
    # generated YAML consumers; do not tune repeatedly on test.
    data: dict[str, Any] = {
        "path": str(root),
        "train": str(layout["train"]),
        "val": str(layout.get("val", layout["test"])),
    }
    if "test" in layout:
        data["test"] = str(layout["test"])
    data["names"] = names
    output = (
        Path(output_path).expanduser()
        if output_path
        else root / "data.yaml"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(data, sort_keys=False), encoding="utf-8"
    )
    return output


def ensure_data_yaml(root: str | Path, generated_name: str) -> Path:
    """Return the dataset's data.yaml, generating one if layout+classes
    are known. Raises ValueError with a clear message otherwise."""
    root = Path(root).expanduser()
    existing = find_data_yaml(root)
    if existing:
        return existing
    from .config import PROJECT_ROOT

    return generate_data_yaml(
        root, PROJECT_ROOT / "configs" / f"generated_{generated_name}.yaml"
    )


# --------------------------------------------------------------------------
# Checking
# --------------------------------------------------------------------------

def _resolve_split_paths(
    data: dict[str, Any], yaml_path: Path
) -> dict[str, list[Path]]:
    base = yaml_path.parent
    if data.get("path"):
        path_value = Path(str(data["path"])).expanduser()
        base = path_value if path_value.is_absolute() else (base / path_value)
    splits: dict[str, list[Path]] = {}
    for key, split in SPLIT_ALIASES.items():
        if key not in data or split in splits:
            continue
        value = data[key]
        values = value if isinstance(value, list) else [value]
        resolved = []
        for item in values:
            item_path = Path(str(item)).expanduser()
            resolved.append(
                item_path if item_path.is_absolute() else (base / item_path)
            )
        splits[split] = resolved
    return splits


def _images_in(path: Path) -> list[Path]:
    if path.is_file() and path.suffix.lower() == ".txt":
        return [
            Path(line.strip())
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if path.is_dir():
        return sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    return []


def _check_split(
    report: DatasetReport,
    split: str,
    image_paths: list[Path],
    labels_dirs: list[Path],
    class_counter: Counter,
) -> None:
    split_report = SplitReport(name=split, images=len(image_paths))
    report.splits[split] = split_report
    invalid = 0

    def add_error(message: str) -> None:
        nonlocal invalid
        invalid += 1
        if invalid <= MAX_ERROR_EXAMPLES:
            report.errors.append(message)

    # Map label stem -> file once (handles sharded label folders too).
    label_map: dict[str, Path] = {}
    for labels_dir in labels_dirs:
        if labels_dir.is_dir():
            for candidate in labels_dir.rglob("*.txt"):
                label_map.setdefault(candidate.stem, candidate)

    for image in image_paths:
        label_file = label_map.get(image.stem)
        if label_file is None:
            split_report.missing_labels += 1
            continue
        split_report.label_files += 1
        lines = [
            line.strip()
            for line in label_file.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if line.strip()
        ]
        if not lines:
            split_report.empty_labels += 1
            continue
        for line_number, line in enumerate(lines, start=1):
            parts = line.split()
            where = f"{label_file.name} line {line_number}"
            if len(parts) != 5:
                add_error(
                    f"{where}: expected 5 values "
                    f"(class x_center y_center width height), "
                    f"found {len(parts)}."
                )
                continue
            try:
                class_id = int(float(parts[0]))
                coords = [float(value) for value in parts[1:]]
            except ValueError:
                add_error(f"{where}: non-numeric value in '{line}'.")
                continue
            if report.class_names and not (
                0 <= class_id < len(report.class_names)
            ):
                add_error(
                    f"{where}: class id {class_id} is outside "
                    f"0..{len(report.class_names) - 1}."
                )
                continue
            x_center, y_center, width, height = coords
            if not all(0.0 <= value <= 1.0 for value in coords):
                add_error(
                    f"{where}: coordinates must be normalised to [0, 1], "
                    f"found {coords}."
                )
                continue
            if width <= 0 or height <= 0:
                add_error(
                    f"{where}: width/height must be > 0, "
                    f"found width={width}, height={height}."
                )
                continue
            split_report.instances += 1
            name = (
                report.class_names[class_id]
                if report.class_names
                else str(class_id)
            )
            class_counter[name] += 1
    if invalid > MAX_ERROR_EXAMPLES:
        report.errors.append(
            f"...and {invalid - MAX_ERROR_EXAMPLES} more invalid label "
            f"lines in the {split} split."
        )
    if split_report.missing_labels:
        report.warnings.append(
            f"{split}: {split_report.missing_labels} image(s) have no "
            "label file. YOLO treats them as background images - fine if "
            "intended, a problem if labels were lost."
        )
    if split_report.empty_labels:
        report.warnings.append(
            f"{split}: {split_report.empty_labels} empty label file(s) "
            "(background images)."
        )


def check_dataset(
    root: str | Path | None = None,
    data_yaml: str | Path | None = None,
) -> DatasetReport:
    """Validate a dataset folder and/or an explicit data.yaml.

    Never raises for a missing/empty dataset: the problem is returned in
    ``report.errors`` so CLIs can print it cleanly without a traceback.
    """
    report = DatasetReport()
    yaml_path = Path(data_yaml).expanduser() if data_yaml else None
    root_path = Path(root).expanduser() if root else None
    if yaml_path and root_path is None:
        root_path = yaml_path.parent
    report.root = root_path
    report.data_yaml = yaml_path

    if root_path is None and yaml_path is None:
        report.errors.append("No dataset folder or data.yaml was given.")
        return report
    if root_path is not None and not root_path.exists():
        report.errors.append(
            f"Dataset folder does not exist yet: {root_path}. "
            "Put the dataset there first (see README.md), then re-run."
        )
        return report
    if yaml_path is not None and not yaml_path.is_file():
        report.errors.append(f"data.yaml not found: {yaml_path}")
        return report
    if yaml_path is None and root_path is not None:
        yaml_path = find_data_yaml(root_path)
        report.data_yaml = yaml_path

    split_image_dirs: dict[str, list[Path]] = {}

    if yaml_path is not None:
        try:
            data = _load_yaml(yaml_path)
        except Exception as exc:  # clean message, no traceback in CLI
            report.errors.append(f"Could not read {yaml_path}: {exc}")
            return report
        report.class_names = normalize_class_names(data.get("names"))
        split_image_dirs = _resolve_split_paths(data, yaml_path)
    elif root_path is not None:
        report.class_names = read_classes_file(root_path)
        split_image_dirs = {
            split: [path] for split, path in detect_layout(root_path).items()
        }

    if not report.class_names:
        report.errors.append(
            "Class names are unknown. The dataset must provide them in "
            "data.yaml ('names:') or classes.txt, in the exact order used "
            "by the label files. They are not guessed here, because a "
            "wrong class order silently ruins training."
        )
    if not split_image_dirs:
        report.errors.append(
            "No train/val/test image folders found. Expected either "
            "images/train + images/val (+ labels/train + labels/val), or "
            "train/images + valid/images (+ train/labels + valid/labels), "
            "or a data.yaml pointing at the splits. If this is still the "
            "empty placeholder folder, add the dataset first."
        )
        return report
    if "train" not in split_image_dirs:
        report.errors.append("Missing 'train' split.")
    if "val" not in split_image_dirs and "test" not in split_image_dirs:
        report.errors.append("Missing 'val'/'test' split.")
    if "val" not in split_image_dirs and "test" in split_image_dirs:
        report.warnings.append(
            "Two-place split (train + test, no separate val). For baseline "
            "training val points at test; do not tune repeatedly on test."
        )
    if "test" not in split_image_dirs:
        report.warnings.append(
            "No 'test' split found. Training can still run; keep a held-out "
            "test set for honest final numbers if possible."
        )

    class_counter: Counter = Counter()
    seen_dir_sets: dict[tuple[str, ...], str] = {}
    for split in ("train", "val", "test"):
        dirs = split_image_dirs.get(split)
        if not dirs:
            continue
        dir_key = tuple(str(d.resolve()) if d.exists() else str(d)
                          for d in dirs)
        if dir_key in seen_dir_sets:
            # e.g. val == test in a two-place baseline YAML: report the
            # split, but do not double-count boxes per class.
            previous = report.splits[seen_dir_sets[dir_key]]
            report.splits[split] = SplitReport(
                name=split,
                images=previous.images,
                label_files=previous.label_files,
                missing_labels=previous.missing_labels,
                empty_labels=previous.empty_labels,
                instances=previous.instances,
            )
            continue
        seen_dir_sets[dir_key] = split
        images: list[Path] = []
        labels_dirs: list[Path] = []
        for directory in dirs:
            if not directory.exists():
                report.errors.append(
                    f"{split}: path from data.yaml does not exist: "
                    f"{directory}"
                )
                continue
            images.extend(_images_in(directory))
            if directory.is_dir():
                labels_dirs.append(labels_dir_for(directory))
        if not images:
            report.errors.append(f"{split}: 0 images found.")
        _check_split(report, split, images, labels_dirs, class_counter)

    report.class_counts = dict(class_counter)
    if report.class_names:
        for name in report.class_names:
            if class_counter.get(name, 0) == 0:
                report.warnings.append(
                    f"Class '{name}' has 0 annotated boxes in the dataset."
                )
    return report
