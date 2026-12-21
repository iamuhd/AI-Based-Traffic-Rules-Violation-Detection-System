"""Make a deterministic small subset for CPU baseline smoke training.

Full BDD100K training belongs on a GPU (Colab/Kaggle, see
notebooks/bdd100k_full_training.ipynb). This subset exists so the whole pipeline
(train -> validate -> predict) can be proven working on a CPU tonight.
It does NOT modify the full train/test split.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

CLASSES = [
    "person", "rider", "car", "truck", "bus",
    "train", "motor", "bike", "traffic light", "traffic sign",
]


def link_or_copy(src: Path, dest: Path) -> None:
    if dest.exists() or dest.is_symlink():
        return
    try:
        dest.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/bdd100k",
                        help="Full split folder with train/ and test/")
    parser.add_argument("--output", default="datasets/bdd100k_subset")
    parser.add_argument("--train-n", type=int, default=2000)
    parser.add_argument("--test-n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = Path(args.dataset).expanduser()
    output = Path(args.output).expanduser()
    rng = random.Random(args.seed)

    for split, count in (("train", args.train_n), ("test", args.test_n)):
        images = sorted((dataset / split / "images").glob("*.jpg"))
        if len(images) < count:
            raise SystemExit(
                f"{split}: only {len(images)} images, need {count}. "
                "Run prepare_bdd100k.py first."
            )
        chosen = rng.sample(images, count)
        (output / split / "images").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)
        for image in chosen:
            link_or_copy(image, output / split / "images" / image.name)
            label = dataset / split / "labels" / f"{image.stem}.txt"
            link_or_copy(label, output / split / "labels" / label.name)
        print(f"{split}: {count} images (seed {args.seed})")

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    (output / "data.yaml").write_text(
        "# CPU baseline subset of BDD100K (seed 42). NOT full training.\n"
        f"path: {output.resolve()}\n"
        "train: train/images\nval: test/images\ntest: test/images\n"
        "names:\n" + names + "\n",
        encoding="utf-8",
    )
    print(f"Subset ready: {output} (data.yaml written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
