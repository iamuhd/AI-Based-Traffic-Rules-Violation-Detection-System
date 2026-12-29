# Project TODO

This list tracks remaining work after splitting the plate OCR notebook into a
package. Dataset-dependent results are intentionally left open until permitted
data and a held-out split are available.

## OCR folder follow-up

- [ ] Obtain permitted Pakistani plate crops and labels covering day/night,
  blur, occlusion, and varied camera angles; record provenance and license.
- [ ] Train and version a plate-localization model on the project data. The
  BDD100K checkpoint is for vehicle detection/tracking, not plate localization.
- [ ] Evaluate plate localization and OCR on a held-out, source-separated split;
  report detector metrics, character-level accuracy, exact-plate accuracy, and
  results by condition.
- [ ] Calibrate OCR confidence and uncertainty thresholds against labeled data.
- [x] Report plate-detector confidence separately from OCR confidence and
  document that OCR confidence is an uncalibrated character-weighted aggregate
  of EasyOCR region confidences (`OCR/readme.md`).
- [ ] Expose per-character confidence if supported by the selected OCR engine;
  EasyOCR's current integration only exposes region-level confidence.
- [x] Add unit coverage for OCR normalization, consensus/uncertainty behavior,
  unsafe archive paths, and mocked timestamped CSV/crop output
  (`OCR/tests/test_plate_ocr.py`).
- [ ] Add direct tests for crop bounds/preprocessing and detector/OCR model
  result handling.
- [ ] Add real or representative fixtures for blurred and occluded plate cases.
- [ ] Benchmark OCR latency and end-to-end FPS on documented CPU/GPU settings.
- [ ] Set and document access controls, retention, and redaction expectations
  for plate text and stored crops in local/demo deployments.
- [x] Reject archive paths that escape the extraction directory and require one
  `data.yaml` for ZIP training (`OCR/plate_ocr/train.py`).
- [ ] Bound compressed and expanded dataset archive size before extraction.
- [ ] Validate dataset YAML paths/content and detect stale or mismatched
  configurations before training.

## Cross-folder work: seven work areas

### 1. Core architecture, repository setup, and video I/O

- [ ] Define a shared `FramePacket` contract with frame ID, source ID,
  timestamp, dimensions, and image data.
- [ ] Add validated file/webcam input, processing-job lifecycle, cancellation,
  and explicit partial/failure status.

### 2. Dataset curation, local footage, and annotation

- [ ] Collect only permitted footage and document provenance, consent, and
  dataset terms.
- [ ] Annotate vehicles, riders, helmets, driver/seat-belt regions, signal
  states, plates/text, road geometry, and violation events as applicable.
- [ ] Split by source video/camera before extracting frames; retain condition
  labels and keep evaluation data separate from tuning.

### 3. Object detection setup and YOLO baseline

- [ ] Define a shared detection schema based on class name, confidence, and
  geometry, and integrate the YOLO detector with the video pipeline.
- [x] Document the BDD100K checkpoint as a vehicle detector and keep it distinct
  from the required plate-localization model (`OCR/readme.md`).
- [ ] Validate checkpoint class names at runtime and pass detections through
  the shared class-name/geometry schema instead of hard-coded class IDs.
- [ ] Report per-class precision, recall, F1, mAP@0.5, model provenance, and
  held-out split details.

### 4. ByteTrack integration and spatial rules

- [ ] Connect video frames, detections, and ByteTrack state through one pipeline
  while preserving job-scoped IDs and timestamps.
- [ ] Feed tracked objects into the existing scene-configured rule engine and
  persist pending candidate events with rule/scene versions.
- [ ] Associate OCR results and evidence references with the matching candidate
  without allowing OCR to confirm or reject a violation.

### 5. Nighttime enhancement and RF/SVM

- [ ] Implement the optional Random Forest Regression gamma/CLAHE enhancement
  service with reproducible configuration.
- [ ] Define the RF/SVM classification task, labels, features, and mapping before
  training or comparison.
- [ ] Compare original and enhanced frames, plus classifier baselines, on fixed
  held-out data and report per-condition metrics and FPS.

### 6. Number plate cropping and OCR pipeline

- [ ] Complete the OCR follow-up items above and expose the OCR result through
  the shared pipeline contract.
- [ ] Run an integration check with the vehicle detector/tracker and verify the
  plate crop, vehicle ID, timestamp, and uncertainty survive the handoff.

### 7. Evidence logger, evaluation, and literature review

- [ ] Persist each pending violation with type, timestamp, track, plate status,
  model/rule versions, and source/annotated/plate evidence references.
- [ ] Add authorized reviewer confirm/reject workflow, evidence access control,
  retention, and appropriate face redaction.
- [ ] Report end-to-end false alarms, correct detections, OCR metrics,
  robustness conditions, stage latency, and FPS on fixed test data.
- [ ] Document relevant literature, dataset terms, domain mismatch, and
  limitations alongside the reported results.
