# Number Plate Detection and OCR

The original Colab notebook is now a workflow wrapper; implementation lives in
the `plate_ocr` package so training, evaluation, image processing, recognition,
tracking, and voting can be tested independently.

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Vehicle classes, OCR allowlist, and region words to ignore |
| `image.py` | Plate crop and OCR preprocessing variants |
| `recognition.py` | OCR normalization and loose plate-format checks |
| `pipeline.py` | YOLO plate localization and EasyOCR integration |
| `voting.py` | Confidence/vote aggregation per ByteTrack vehicle ID |
| `video.py` | Video decoding, vehicle tracking, OCR sampling, and CSV/crop output |
| `train.py` | Safe YOLO dataset ZIP extraction and detector training |
| `evaluate.py` | Precision, recall, and mAP@0.5 evaluation |
| `cli.py` | Command-line interface for processing a video |

## Install and run

From the repository root:

```bash
python -m pip install ultralytics easyocr opencv-python
PYTHONPATH=OCR python -m plate_ocr --video traffic.mp4 --plate-model plate_best.pt --out-dir output
```

Run the module from `OCR/` or set `PYTHONPATH=OCR` from the repository root.
By default, vehicle tracking uses the repository's
`YOLO_Baseline/bdd100k_full/best.pt` weights and BDD100K vehicle classes
`2 3 4 6` (car, truck, bus, motor). Override these together with
`--vehicle-model` and `--vehicle-classes` if using a different vehicle model.
This checkpoint does **not** detect plates; `--plate-model` must still point to
a separately trained plate-localization model.
Use `--cpu` to disable EasyOCR's GPU mode. `--every` controls OCR sampling;
ByteTrack still receives every decoded frame so its track state stays current.
The output is `plates.csv` plus the highest-confidence crop per track. Text,
confidence, and an uncertainty flag remain separate; this demo only emits
reviewable OCR records and does not confirm violations or initiate penalties.
Detected but unreadable plates are retained with empty text and an uncertain
status. This standalone demo does not add violation types, event timestamps, or
review decisions; its timestamp is for the selected OCR frame, not a violation
event. Those event records belong to the integrated backend pipeline.
The CSV includes vehicle ID, consensus text, OCR confidence, plate-detector
confidence, uncertainty reasons, and the frame number/timestamp of the selected
crop. OCR confidence is a character-count-weighted average of EasyOCR region
confidences; it is not a calibrated per-character probability.

## Train and evaluate

Training expects a YOLO-format ZIP containing exactly one `data.yaml`, or a
direct path to a `data.yaml`:

```bash
python - <<'PY'
from plate_ocr.train import train_plate_detector
from plate_ocr.evaluate import evaluate_plate_detector

model = train_plate_detector("plates.zip", project="runs", name="plate")
print(evaluate_plate_detector(model, "dataset/data.yaml"))
PY
```

The ZIP extractor rejects paths that escape its destination. Training and
evaluation require the dataset and model files to be available locally.

## Validation and limitations

Run focused, dependency-light tests from the repository root:

```bash
PYTHONPATH=OCR python -m unittest discover -s OCR/tests -v
```

The checked-in code has not been evaluated against a labeled plate test split,
so no OCR accuracy or runtime claim is made. For PRD evaluation, report
character-level and full-plate accuracy by lighting/occlusion condition, and
retain low-confidence or low-vote reads as uncertain for human review.
