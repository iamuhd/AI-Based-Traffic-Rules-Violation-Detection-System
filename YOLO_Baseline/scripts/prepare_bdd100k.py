"""Download BDD100K and split it into exactly two places: train and test.

Task 3 (Faizan) baseline data preparation.

Split used here (documented honestly):
  * train place = official BDD100K ``train`` split (70,000 images)
  * test  place = official BDD100K ``val`` split (10,000 images), used as
    the held-out test set for baseline metrics.

Why not the official ``test`` split (20,000 images)? In the original
BDD100K release its detection labels were withheld, so it cannot produce
Precision/Recall/mAP numbers. The labelled data is train + val.

Note on the often-quoted 69,863 number: the old 2018 single-file label
release (``bdd100k_labels_images_train.json``) covers 69,863 train images.
The per-image label files used here cover all 70,000 train images, so the
actual train count produced by this script is 70,000. Counts printed by
this script are counted from disk, never assumed.

Classes (10, in label-id order): person, rider, car, truck, bus, train,
motor, bike, traffic light, traffic sign. There is NO helmet class in
BDD100K; helmet will be annotated later if the team needs it.

Sources:
  * berkeley (default): original zips from the Berkeley file server
    (bdd100k_images_100k.zip + bdd100k_labels.zip), as referenced by the
    Hugging Face redistribution card.
  * huggingface: dronefreak/BDD100K snapshot (train/val parts only).

License: BDD100K data license -- educational/research/not-for-profit use
with the copyright notice carried forward. See README_SPLIT.md written
into the output folder. Credit: Yu et al., CVPR 2020, UC Berkeley / BAIR.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

CLASSES = [
    "person", "rider", "car", "truck", "bus",
    "train", "motor", "bike", "traffic light", "traffic sign",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
IMG_W, IMG_H = 1280, 720

BERKELEY_BASE = "http://128.32.162.150/bdd100k"
ZIPS = ["bdd100k_images_100k.zip", "bdd100k_labels.zip"]

LICENSE_NOTICE = """\
BDD100K data license notice (carried forward as required):
Copyright (c) 2018. The Regents of the University of California (Regents).
All Rights Reserved. Permission to use, copy, modify, and distribute this
software and its documentation for educational, research, and
not-for-profit purposes, without fee and without a signed licensing
agreement, is granted provided this notice appears in all copies.
Commercial use is restricted to BDD and BAIR Commons members/affiliates.
Credit: Fisher Yu et al., "BDD100K: A Diverse Driving Dataset for
Heterogeneous Multitask Learning", CVPR 2020, UC Berkeley / BAIR.
"""


def convert_objects(objects: list[dict]) -> tuple[list[str], Counter]:
    """BDD100K JSON objects -> YOLO label lines. Drops lane/area polygons
    (poly2d, a different task), unknown categories and zero-size boxes."""
    lines: list[str] = []
    counts: Counter = Counter()
    for obj in objects:
        category = obj.get("category")
        box = obj.get("box2d")
        if category not in CLASS_TO_ID or not box:
            continue
        x1 = min(max(float(box["x1"]), 0.0), IMG_W)
        x2 = min(max(float(box["x2"]), 0.0), IMG_W)
        y1 = min(max(float(box["y1"]), 0.0), IMG_H)
        y2 = min(max(float(box["y2"]), 0.0), IMG_H)
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            continue
        xc = ((x1 + x2) / 2) / IMG_W
        yc = ((y1 + y2) / 2) / IMG_H
        lines.append(
            f"{CLASS_TO_ID[category]} {xc:.6f} {yc:.6f} "
            f"{width / IMG_W:.6f} {height / IMG_H:.6f}"
        )
        counts[category] += 1
    return lines, counts


def download_berkeley(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in ZIPS:
        dest = raw_dir / name
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"[skip] {dest} already downloaded "
                  f"({dest.stat().st_size / 1e9:.2f} GB)")
            continue
        url = f"{BERKELEY_BASE}/{name}"
        print(f"[download] {url} -> {dest}")
        tmp = dest.with_suffix(".zip.part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
        print(f"[done] {name}: {dest.stat().st_size / 1e9:.2f} GB")


def download_huggingface(raw_dir: Path) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is not installed. Run: "
            "pip install huggingface_hub  (or use --source berkeley)"
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    print("[download] dronefreak/BDD100K (train/val images + labels)")
    snapshot_download(
        repo_id="dronefreak/BDD100K",
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=[
            "README.md",
            "data/images_100k/100k/train/**/*.jpg",
            "data/images_100k/100k/val/**/*.jpg",
            "data/labels/100k/train/**/*.json",
            "data/labels/100k/val/**/*.json",
        ],
    )


def extract_zips(raw_dir: Path) -> Path:
    extracted = raw_dir / "extracted"
    for name in ZIPS:
        zip_path = raw_dir / name
        marker = extracted / (name + ".done")
        if marker.is_file():
            print(f"[skip] {name} already extracted")
            continue
        if not zip_path.is_file():
            raise SystemExit(
                f"Missing {zip_path}. Run without --skip-download first."
            )
        print(f"[extract] {name} ...")
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted)
        marker.write_text("ok\n", encoding="utf-8")
    return extracted


def find_split_dirs(root: Path, split: str) -> tuple[Path, Path]:
    """Locate (images_dir, labels_json_dir) for an official split under
    either the Berkeley zip layout or the Hugging Face sharded layout."""
    image_candidates = [
        root / "bdd100k" / "images" / "100k" / split,
        root / "images" / "100k" / split,
        root / "data" / "images_100k" / "100k" / split,
        root / "images_100k" / "100k" / split,
        root / "100k" / split,  # Berkeley zips extract to 100k/<split>/
    ]
    label_candidates = [
        root / "bdd100k" / "labels" / "100k" / split,
        root / "labels" / "100k" / split,
        root / "data" / "labels" / "100k" / split,
        root / "100k" / split,  # same merged folder as images after unzip
    ]
    images = next((p for p in image_candidates if p.is_dir()), None)
    labels = next((p for p in label_candidates if p.is_dir()), None)
    if images is None or labels is None:
        # Fallback: search by folder name pattern.
        for path in root.rglob(split):
            if path.is_dir() and any(path.rglob("*.jpg")) and images is None:
                images = path
            if path.is_dir() and any(path.rglob("*.json")) and labels is None:
                labels = path
    if images is None or labels is None:
        raise SystemExit(
            f"Could not find {split} images/labels under {root}. "
            f"images={images} labels={labels}"
        )
    return images, labels


def link_or_copy(src: Path, dest: Path) -> None:
    if dest.exists():
        return
    try:
        os.link(src, dest)  # hardlink: no extra disk for ~6 GB of images
    except OSError:
        shutil.copy2(src, dest)


def build_split(images_dir: Path, labels_dir: Path, out_dir: Path) -> dict:
    out_images = out_dir / "images"
    out_labels = out_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    label_json = {p.stem: p for p in labels_dir.rglob("*.json")
                  if p.name != "metadata.jsonl"}
    images = sorted(p for p in images_dir.rglob("*.jpg"))
    class_counts: Counter = Counter()
    missing_labels = 0
    total_boxes = 0
    for image in images:
        link_or_copy(image, out_images / image.name)
        label_path = out_labels / f"{image.stem}.txt"
        source_json = label_json.get(image.stem)
        if source_json is None:
            missing_labels += 1
            if not label_path.exists():
                label_path.write_text("", encoding="utf-8")
            continue
        if label_path.exists() and label_path.stat().st_size > 0:
            # Already converted in a previous run; still count boxes.
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    class_counts[CLASSES[int(line.split()[0])]] += 1
                    total_boxes += 1
            continue
        data = json.loads(source_json.read_text(encoding="utf-8"))
        objects = []
        for frame in data.get("frames", []):
            objects.extend(frame.get("objects", []))
        lines, counts = convert_objects(objects)
        label_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        class_counts.update(counts)
        total_boxes += len(lines)

    return {
        "images": len(images),
        "label_files": len(list(out_labels.glob("*.txt"))),
        "missing_label_json": missing_labels,
        "boxes": total_boxes,
        "class_counts": {name: class_counts.get(name, 0) for name in CLASSES},
    }


def write_outputs(output: Path, summary: dict) -> None:
    (output / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    train, test = summary["train"], summary["test"]
    rows = "\n".join(
        f"| {name} | {train['class_counts'][name]:,} | "
        f"{test['class_counts'][name]:,} |"
        for name in CLASSES
    )
    (output / "README_SPLIT.md").write_text(
        f"""# BDD100K split for Task 3 baseline

Two places only, as instructed:

| Place | Source split | Images | Boxes |
|---|---|---:|---:|
| `train/` | official BDD100K train | {train['images']:,} | {train['boxes']:,} |
| `test/` | official BDD100K val (held-out test for metrics) | {test['images']:,} | {test['boxes']:,} |

Official BDD100K test (20,000 images) is not used: its detection labels
were withheld in the original release, so no metrics can be computed on
it. The 69,863 figure in some write-ups comes from the old 2018
single-file label release; the per-image labels used here cover all
70,000 train images. Counts above were counted from disk by
`prepare_bdd100k.py`.

Labels were converted from BDD100K JSON `box2d` (1280x720 pixels) to
YOLO txt (`class x_center y_center width height`, normalised).
Lane/drivable-area polygons and zero-size boxes were dropped.

Classes (10): {", ".join(CLASSES)}.
No helmet class exists in BDD100K; helmet will be annotated later if
needed (team decision, Task 2 annotation).

| Class | Train boxes | Test boxes |
|---|---:|---:|
{rows}

{LICENSE_NOTICE}
""",
        encoding="utf-8",
    )
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    yaml_text = (
        "# BDD100K Task 3 baseline. test = official val (held out).\n"
        "# val points at the same test place for baseline training only;\n"
        "# do not tune hyperparameters on it repeatedly.\n"
        f"path: {output.resolve()}\n"
        "train: train/images\n"
        "val: test/images\n"
        "test: test/images\n"
        "names:\n" + names + "\n"
    )
    (output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    project_configs = Path(__file__).resolve().parent / "configs"
    project_configs.mkdir(exist_ok=True)
    (project_configs / "bdd100k.yaml").write_text(yaml_text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="datasets/bdd100k",
                        help="Split output folder (train/ + test/)")
    parser.add_argument("--raw-dir", default="datasets/bdd100k_raw",
                        help="Where raw downloads are kept")
    parser.add_argument("--source", choices=["berkeley", "huggingface"],
                        default="berkeley")
    parser.add_argument("--skip-download", action="store_true",
                        help="Use raw files already in --raw-dir")
    args = parser.parse_args(argv)

    output = Path(args.output).expanduser()
    raw_dir = Path(args.raw_dir).expanduser()

    if not args.skip_download:
        if args.source == "berkeley":
            download_berkeley(raw_dir)
        else:
            download_huggingface(raw_dir)

    if args.source == "berkeley" or (raw_dir / ZIPS[0]).is_file():
        search_root = extract_zips(raw_dir)
    else:
        search_root = raw_dir

    summary: dict = {"source": args.source, "classes": CLASSES}
    for official, place in (("train", "train"), ("val", "test")):
        images_dir, labels_dir = find_split_dirs(search_root, official)
        print(f"[split] official {official} -> {output / place} "
              f"(images: {images_dir}, labels: {labels_dir})")
        summary[place] = build_split(images_dir, labels_dir, output / place)
        print(f"        {summary[place]['images']:,} images, "
              f"{summary[place]['boxes']:,} boxes, "
              f"missing label json: {summary[place]['missing_label_json']}")

    train_names = {p.name for p in (output / "train" / "images").glob("*.jpg")}
    test_names = {p.name for p in (output / "test" / "images").glob("*.jpg")}
    overlap = train_names & test_names
    summary["train_test_filename_overlap"] = len(overlap)
    if overlap:
        print(f"ERROR: {len(overlap)} filenames in both train and test!",
              file=sys.stderr)
        return 2

    write_outputs(output, summary)
    print(f"[done] split ready at {output} "
          f"(train {summary['train']['images']:,}, "
          f"test {summary['test']['images']:,}, overlap 0)")
    print("Next: python -m scripts.check_dataset --data "
          f"{output / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
