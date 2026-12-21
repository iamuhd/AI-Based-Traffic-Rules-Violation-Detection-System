"""CPU baseline smoke training on a BDD100K subset (Task 3).

Trains YOLO11n on the deterministic subset
(see scripts/create_baseline_subset.py),
validates on the held-out test subset, saves 4 annotated sample
predictions, metrics JSON, and a copy of best.pt into outputs/.

This is a subset baseline to prove the pipeline tonight. Full-dataset
training (70,000 train images) belongs on a GPU:
see notebooks/bdd100k_full_training.ipynb.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/bdd100k_subset/data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="bdd100k_baseline_subset")
    args = parser.parse_args()

    from ultralytics import YOLO

    data = Path(args.data)
    if not data.is_file():
        print(f"data.yaml not found: {data}. "
              "Run scripts/prepare_bdd100k.py + "
              "scripts/create_baseline_subset.py first.")
        return 2

    project_root = Path(__file__).resolve().parents[1]
    outputs = project_root / "outputs"
    evaluation_dir = outputs / "evaluation" / "bdd100k_subset_baseline"
    predictions_dir = outputs / "predictions" / "bdd100k_subset_baseline"
    model_dir = outputs / "models" / "bdd100k_subset_baseline"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    start = time.time()
    model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers,
        seed=args.seed, project="runs/train", name=args.name,
        plots=False, save_period=-1, verbose=True,
    )
    train_seconds = time.time() - start
    best = Path("runs/train") / args.name / "weights" / "best.pt"
    if not best.is_file():
        # Ultralytics may nest runs under runs/detect on some versions.
        candidates = sorted(Path("runs").rglob("best.pt"))
        if not candidates:
            print("Training finished but best.pt not found under runs/")
            return 3
        best = candidates[-1]
    print(f"Best weights: {best}")

    trained = YOLO(str(best))
    metrics_obj = trained.val(
        data=str(data), split="test", imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers,
        plots=False, verbose=True,
    )
    precision = float(metrics_obj.box.mp)
    recall = float(metrics_obj.box.mr)
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    metrics = {
        "model": args.model,
        "dataset": "BDD100K subset (seed 42)",
        "data_yaml": str(data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "train_seconds": round(train_seconds, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": float(metrics_obj.box.map50),
        "map50_95": float(metrics_obj.box.map),
        "classes": list(trained.names.values())
        if isinstance(trained.names, dict) else list(trained.names),
        "best_pt": str(best),
        "note": "Subset baseline smoke training on CPU, NOT full "
                "70,000-image training. Full training: GPU notebook.",
    }
    (evaluation_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    shutil.copy2(best, model_dir / "best.pt")
    print(json.dumps(metrics, indent=2))

    # 4 annotated sample predictions from the test subset.
    import yaml
    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    test_images = Path(cfg["path"]) / cfg["test"]
    samples = sorted(test_images.glob("*.jpg"))[:4]
    if samples:
        results = trained.predict(
            source=[str(s) for s in samples], conf=0.25,
            imgsz=args.imgsz, device=args.device, verbose=False,
        )
        for sample, result in zip(samples, results):
            annotated = result.plot()
            out_path = predictions_dir / f"pred_{sample.name}"
            try:
                import cv2
                cv2.imwrite(str(out_path), annotated)
            except ImportError:
                result.save(filename=str(out_path))
            print(f"sample: {out_path} "
                  f"({len(result.boxes)} detections)")
    print(f"Metrics: {evaluation_dir / 'metrics.json'}")
    print(f"Model copy: {model_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
