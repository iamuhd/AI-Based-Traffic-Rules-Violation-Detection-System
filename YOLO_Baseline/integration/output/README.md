# Detector output contract

Run `python -m scripts.supervisor_demo` from the `YOLO_Baseline` directory.
The demo writes:

- `detections.json` — model/checkpoint provenance and per-image detections.
- `annotated/` — copies of the input images with labeled boxes drawn.

Each image record contains `source_image` (relative to this output folder),
`annotated_image`, and its detections. Each detection contains `class_id`,
`class_name`, `confidence`, `xyxy` (pixel coordinates), `center`, `width`,
and `height`. Future modules should consume `class_name` and geometry from
this JSON/API rather than assuming class IDs from a different model use the
same ordering.

Generated files are ignored by Git by default. The folder is a local handoff
point between detection and downstream modules.
