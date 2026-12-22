# Folder-based integration points

These folders define the current object-detection handoff:

- `input/images/` — add one or more original images for the detection demo.
- `output/detections.json` — structured detections for downstream consumers.
- `output/annotated/` — visual results for review or presentation.

Run the detection step from `YOLO_Baseline` with
`python -m scripts.detection_demo`. The demo processes every supported image
in the folder; pass `--input-dir path/to/image.jpg` to process just one image.
Choose a checkpoint with `--weights path/to/model.pt`. The JSON includes the
resolved path to each source image and the detected class name, confidence,
and box geometry.

This is only the image-detection entry point. Grayscale/night enhancement,
ByteTrack, violation rules, and OCR are not implemented or connected here;
future tasks can consume these inputs/results and add their own stages.
