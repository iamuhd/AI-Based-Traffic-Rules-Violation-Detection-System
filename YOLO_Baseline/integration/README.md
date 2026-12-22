# Folder-based integration points

These folders define the current object-detection handoff:

- `input/images/` — add the five original images for the supervisor demo.
- `output/detections.json` — structured detections for downstream consumers.
- `output/annotated/` — visual results for review or presentation.

Run the detection step from `YOLO_Baseline` with
`python -m scripts.supervisor_demo`. The JSON includes a path to each source
image and the detected class name, confidence, and box geometry. Consumers
can resolve image paths relative to `integration/output/`.

This is only the image-detection entry point. Grayscale/night enhancement,
ByteTrack, violation rules, and OCR are not implemented or connected here;
future tasks can consume these inputs/results and add their own stages.
