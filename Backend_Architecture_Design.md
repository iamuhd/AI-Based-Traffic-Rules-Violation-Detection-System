# Backend Architecture Design

## Document Purpose

This document defines the proposed backend architecture for the AI-Based Traffic Rules Violation Detection System. It translates the requirements in `PRD_AI_Traffic_Violation_Detection.md` into a modular, testable implementation plan.

**Status:** Proposed design

**Scope:** Recorded video, webcam, and traffic camera footage for academic demonstration. Production enforcement, e-challan generation, legal databases, and autonomous penalties are excluded.

## 1. Architecture Goals

- Process video through independent detection, tracking, OCR, enhancement, and rule modules.
- Keep human review separate from automated detection.
- Support interchangeable ML models and configurable road-scene rules.
- Preserve evidence while limiting access to video and registration data.
- Produce reproducible processing results for evaluation.
- Support local prototype deployment and optional containerized deployment.

## 2. Proposed Technology Stack

| Area | Proposed Choice | Reason |
|---|---|---|
| API service | FastAPI with ASGI (Uvicorn) | Fast Python integration with Pydantic validation and OpenAPI |
| AI runtime | Python 3.11+ | Matches the project language and CV/ML ecosystem |
| Detection | Ultralytics YOLO lightweight model | Vehicle, rider, helmet, and traffic-light detection |
| Tracking | ByteTrack | Consistent vehicle IDs across frames |
| ML experiments | Scikit-learn Random Forest and SVM | Classification baselines and comparisons |
| Enhancement | Random Forest Regression, OpenCV Gamma/CLAHE | Nighttime frame enhancement |
| OCR | EasyOCR or PaddleOCR | Number-plate text extraction with configurable engine |
| Metadata database | PostgreSQL for deployment; SQLite for local demo | Queryable, durable processing and review data |
| Evidence storage | Local object store or S3-compatible storage | Original frames, crops, and redacted review images |
| Task processing | Celery + Redis or a bounded in-process worker | Asynchronous video jobs for the demo and future expansion |
| Containerization | Docker Compose | Reproducible API, worker, database, and storage setup |
| Observability | Structured logs, Prometheus metrics, optional OpenTelemetry | FPS, latency, failures, and resource measurement |

The exact YOLO version and model size are implementation choices. The design requires the selected model to expose bounding boxes, confidence scores, and class names in a common internal schema.

## 3. High-Level Architecture

```text
                         +----------------------+
                         | Web UI / API Client |
                         +----------+-----------+
                                    |
                         Upload/submit and review
                                    v
+----------------------------+ REST/JSON API +----------------------------+
| FastAPI Application        |<----------->| Authentication/Authorization|
+-------------+--------------+             +-------------+-------------+
              |                                        |
       create/list/update jobs                 role checks
              v                                        |
+---------------------------+                           |
| Job and Metadata Service  |---------------------------+
+-------------+-------------+
              |
              v
+---------------------------+             +-------------------+
| Task Queue and Worker    |-------------| Evidence Storage  |
+-------------+-------------+             +---------+---------+
              |                                     ^
              v                                     |
+----------------------------------------------------------+
| Frame Processing Pipeline                                |
| Input -> Preprocess -> Enhance -> Detect -> Track        |
|       -> Rule Evaluate -> OCR -> Evidence/Record         |
+----------------------------------------------------------+
              |
              v
+---------------------------+             +-------------------+
| Metadata Database         |             | ML Model Registry |
+---------------------------+             +-------------------+
```

## 4. Processing Pipeline

### 4.1 Job Lifecycle

1. A reviewer or local operator submits a video, camera stream reference, or webcam session.
2. The API validates the source, scene configuration, and file limits.
3. The API creates a `processing_job` with `queued` status.
4. A worker moves the job to `running` and processes frames.
5. The worker writes periodic progress and summary metrics.
6. Each violation candidate is written as a reviewable event.
7. The job finishes with `completed`, `partial`, or `failed`.

Recommended statuses:

- `queued`
- `running`
- `completed`
- `partial`
- `failed`
- `cancelled`

Partial completion is preferable to silently truncating processing. A partial result must identify processed frames and the failure reason.

### 4.2 Frame Processing Sequence

```text
Frame
  -> Decode and resize
  -> Optional noise/brightness/contrast preprocessing
  -> Optional night enhancement
  -> YOLO object detection
  -> Optional RF/SVM object classification
  -> ByteTrack vehicle tracking
  -> Rule evaluation
  -> Number-plate OCR for eligible violations
  -> Evidence creation
  -> Violation candidate persistence
```

Night enhancement must be optional and controlled by a scene or runtime setting. Enhanced and original frames should be retained or evaluated independently in benchmark runs.

## 5. Core Components

### 5.1 Input Adapter

Responsible for:

- Recorded video file validation
- Frame decoding
- Webcam capture
- Camera URL or RTSP adapter, if enabled for the demo
- Frame normalization
- Source metadata capture

The adapter must expose a uniform `FramePacket` containing `frame_id`, `timestamp_ms`, `source_id`, dimensions, and the BGR/RGB image.

### 5.2 Preprocessing Service

Applies resize, noise reduction, brightness correction, and contrast adjustment. Operations must be deterministic and recorded in the job configuration.

The nighttime enhancement service extracts brightness and contrast features, asks the Random Forest Regression model for Gamma and CLAHE parameters, and applies them to the frame. The service must support:

- enhancement disabled
- enhancement enabled
- enhancement debug/benchmark mode

### 5.3 Object Detection Service

Wraps the selected YOLO model behind a common interface:

```python
detect(frame: FramePacket, detector_config: dict) -> list[Detection]
```

Each detection contains:

- class name
- confidence
- bounding box
- track-independent frame identity

The model wrapper must not leak engine-specific output through the rest of the pipeline.

### 5.4 Classification Service

Uses Random Forest or SVM for explicitly selected vehicle/object classification tasks. The selected task, model version, features, label mapping, and confidence threshold must be recorded with each result.

This service is an experiment module. It must not silently override YOLO detections or violate the common detector schema.

### 5.5 Tracking Service

ByteTrack assigns a stable track ID to vehicles across frames. The tracking service owns track state and exposes:

- current tracked positions
- track history
- track direction
- track age
- track confidence

IDs are scoped to one processing job and must not be reused across separate jobs.

### 5.6 Violation Engine

The violation engine evaluates rule expressions against configured scene geometry and tracked objects. It must use rule-based logic and never generate a confirmed penalty.

Scene configuration includes:

- lane polygons
- stop-line segments
- allowed direction vectors
- traffic-light position or linkage
- signal state source
- motorcycle and vehicle classes
- confidence thresholds
- minimum track length

The engine produces `ViolationCandidate` records with evidence references and rule-specific details.

### 5.7 OCR Service

The OCR service detects or receives a plate region, preprocesses it, runs the selected OCR engine, and returns normalized text plus character and engine confidence.

Low-confidence and ambiguous results must remain uncertain. OCR must not be allowed to reject or confirm a violation by itself.

## 6. Violation Logic

### Helmet

Associate a detected rider with a motorcycle or rider track. Check a helmet detection in the rider region for enough consecutive frames. Missing helmet evidence becomes a candidate, not a confirmed violation.

### Seat Belt

Analyze the configured driver region for a seat-belt classification. Require a minimum confidence and track continuity before emitting a candidate.

### Red-Light Crossing

Require:

1. a red traffic-light state,
2. a vehicle track approaching the stop line,
3. evidence that the vehicle crossed or entered the configured region,
4. a confidence threshold that passes scene configuration.

### Wrong-Way

Compare the tracked displacement direction against a configured allowed direction. Require enough movement samples to avoid false flags from one noisy frame.

### Lane/Stop-Line

Evaluate the vehicle's position, track history, and lane polygon or stop-line region. Use configurable dwell time or crossing samples so stationary or marginal detections are not immediately flagged.

Every candidate must include the rule version and configuration version used in evaluation.

## 7. Data Model

### 7.1 Source and Scene

**processing_source**

| Field | Type | Notes |
|---|---|---|
| id | UUID | Primary key |
| name | string | Human-readable label |
| source_type | enum | file, webcam, camera |
| original_uri | string | Protected storage URI |
| metadata | JSON | Resolution, FPS, duration |
| created_at | timestamp | UTC |
| created_by | UUID | User reference |

**scene_configuration**

| Field | Type | Notes |
|---|---|---|
| id | UUID | Primary key |
| name | string | Scene name |
| version | integer | Immutable version |
| lanes | JSON | Lane polygons |
| stop_lines | JSON | Stop-line geometry |
| allowed_directions | JSON | Direction rules |
| thresholds | JSON | Rule-specific thresholds |
| active | boolean | Current scene selection |

### 7.2 Job and Result

**processing_job**

| Field | Type | Notes |
|---|---|---|
| id | UUID | Primary key |
| source_id | UUID | Processing source |
| scene_id | UUID | Scene configuration |
| status | enum | Job lifecycle state |
| progress | float | 0.0 to 1.0 |
| model_versions | JSON | YOLO, RF, SVM, OCR, enhancement versions |
| metrics | JSON | FPS, counts, stage timings |
| error_details | JSON/null | Failure or partial-completion details |
| started_at | timestamp/null | UTC |
| completed_at | timestamp/null | UTC |

**vehicle_track**

| Field | Type | Notes |
|---|---|---|
| id | UUID | Primary key |
| job_id | UUID | Processing job |
| track_number | integer | Job-scoped ByteTrack ID |
| first_seen_ms | integer | First detected timestamp |
| last_seen_ms | integer | Last detected timestamp |
| trajectory | JSON | Bounded position history |
| summary | JSON | Optional class and confidence summary |

**violation_candidate**

| Field | Type | Notes |
|---|---|---|
| id | UUID | Primary key |
| job_id | UUID | Processing job |
| track_id | UUID/null | Vehicle track |
| violation_type | enum | helmet, seatbelt, red_light, wrong_way, lane_stopline |
| timestamp_ms | integer | Event timestamp |
| confidence | float | Rule confidence |
| plate_text | string/null | OCR result |
| plate_status | enum | confirmed, uncertain, unavailable |
| rule_version | string | Rule implementation version |
| scene_version | integer | Scene configuration version |
| evidence_ids | JSON | Evidence references |
| status | enum | pending, confirmed, rejected |
| review_notes | text/null | Reviewer comments |
| reviewed_by | UUID/null | Reviewer |
| reviewed_at | timestamp/null | UTC |

**evidence**

| Field | Type | Notes |
|---|---|---|
| id | UUID | Primary key |
| job_id | UUID | Processing job |
| violation_id | UUID/null | Violation candidate |
| evidence_type | enum | source_frame, annotated_frame, vehicle_crop, plate_crop |
| uri | string | Protected object-storage URI |
| mime_type | string | File media type |
| frame_timestamp_ms | integer | Frame timestamp |
| checksum | string | SHA-256 integrity hash |
| contains_person | boolean | Redaction metadata |

Indexes:

- `processing_job(status, created_at)`
- `violation_candidate(job_id, status, violation_type)`
- `violation_candidate(track_id, timestamp_ms)`
- `vehicle_track(job_id, track_number)`

## 8. API Design

### 8.1 Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/sources/upload` | Upload and register recorded footage |
| `POST` | `/api/v1/jobs` | Start processing for a source and scene |
| `GET` | `/api/v1/jobs/{job_id}` | Read status, progress, metrics, and errors |
| `GET` | `/api/v1/jobs/{job_id}/violations` | List violation candidates with filtering |
| `GET` | `/api/v1/violations/{violation_id}` | Read candidate and evidence metadata |
| `POST` | `/api/v1/violations/{violation_id}/review` | Confirm or reject a candidate |
| `GET` | `/api/v1/violations/{violation_id}/evidence/{evidence_id}` | Stream authorized evidence |
| `GET/POST` | `/api/v1/scenes` | List or create scene configurations |
| `GET/PUT` | `/api/v1/scenes/{scene_id}` | Read or update a scene configuration |
| `GET` | `/api/v1/evaluations/{job_id}` | Read benchmark and robustness metrics |
| `GET` | `/health/live` | Process liveness |
| `GET` | `/health/ready` | Model, database, queue, and storage readiness |

Jobs and violation review endpoints should be paginated and filterable by type, status, source, scene, and time range.

### 8.2 Example Job Submission

```json
{
  "source_id": "5de8d9ce-bd95-4caa-bfd6-1a66f8dc1a91",
  "scene_id": "d92a5d60-1e08-40d3-ae75-3c4e12af09a7",
  "options": {
    "night_enhancement": true,
    "ocr_enabled": true,
    "sample_fps": 12,
    "confidence_profile": "balanced"
  }
}
```

### 8.3 Example Violation Response

```json
{
  "id": "ea4abf53-2f4f-4f36-a1f8-7b6e18fbb8c1",
  "job_id": "46efaf73-a7cd-4a33-8319-6d6f053f5b7d",
  "vehicle_track_id": "7c35f1af-ae9c-4d76-a43c-4e5bc0ef4f08",
  "violation_type": "red_light",
  "timestamp_ms": 43120,
  "confidence": 0.87,
  "plate_text": null,
  "plate_status": "uncertain",
  "status": "pending",
  "evidence_ids": [
    "2d8e16c9-ea5b-4b44-9a5d-44f6fcaf6f87"
  ]
}
```

## 9. Concurrency and Resource Management

- Video jobs run in workers rather than the API request process.
- Queue one bounded job per GPU when CUDA is used.
- Stream progress updates and stage metrics every few seconds.
- Release decoded frame arrays immediately after processing.
- Enforce upload size and maximum frame count.
- Support cancellation and graceful worker shutdown.
- Use file locks or a job claim mechanism to prevent duplicate processing.
- Run frame-stage cleanup in `try/finally` boundaries.

For a one-GPU academic demo, a single worker is enough. Redis/Celery or an equivalent queue becomes useful when concurrent uploads or multiple workers are required.

## 10. Security and Privacy

### 10.1 Access Control

Recommended roles:

- `reviewer`: view evidence and confirm/reject candidates
- `operator`: create jobs and scenes
- `administrator`: manage users and system settings
- `evaluator`: read reports and metrics

At minimum, separate read/write permissions for evidence, scene configuration, and review decisions.

### 10.2 Data Protection

- Store uploads and evidence outside the public web root.
- Enforce authorization before evidence download or streaming.
- Use signed, short-lived URLs for browser evidence delivery when object storage is used.
- Blur faces in public demo evidence where appropriate.
- Encrypt database and object storage when supported by the environment.
- Hash evidence files and store the hashes to detect accidental corruption.
- Retain only footage needed for the academic demo and apply configurable retention.
- Log actions without embedding source footage or OCR text in ordinary application logs.

### 10.3 Input and API Safety

- Validate MIME type and file signatures; do not trust extension alone.
- Limit video size, duration, resolution, and decoding threads.
- Normalize and limit API strings and JSON values.
- Use parameterized database operations.
- Prevent SSRF by rejecting untrusted camera URLs unless explicitly allowlisted.
- Treat OCR and model output as untrusted text.

## 11. Error Handling

The API must return a stable error shape:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "A valid scene_id is required.",
    "details": {}
  }
}
```

Failures must be categorized:

- input validation
- model load
- model inference
- decoder failure
- OCR failure
- queue/storage failure
- worker cancellation

A model or OCR stage may fail independently if the pipeline supports partial output. The pipeline must not mark a failed plate read as a rejection of the violation.

## 12. Observability and Evaluation

Record:

- end-to-end FPS
- per-stage latency
- queue wait time
- object-detection count
- track count
- violation candidate count
- confirmed/rejected counts
- low-confidence OCR count
- GPU and memory usage
- frame drop count
- processed versus total frames

Evaluation outputs should include:

- YOLO precision, recall, F1, and mAP@0.5
- RF/SVM accuracy, precision, recall, and F1
- OCR character-level and full-plate accuracy
- violation false alarms and correct detections
- per-condition FPS and robustness results
- night enhancement comparison using original and enhanced inference

Metrics must use fixed datasets and splits. Numeric targets remain intentionally unspecified until baseline experiments in the PRD timeline.

## 13. Testing Strategy

### Unit Tests

- preprocessing transformations
- scene geometry evaluation
- red-light crossing state
- wrong-way direction
- track history handling
- OCR confidence normalization
- API validation

### Integration Tests

- upload -> queued job -> worker -> database -> evidence
- scene update -> candidate rule version
- reviewer confirmation and rejection
- evidence authorization
- storage failure and partial completion

### Model Tests

- known detections for the selected YOLO classes
- RF/SVM classification fixtures
- nighttime enhancement model input/output
- OCR plate fixtures
- empty, blurred, occluded, and uncertain plate cases

### Benchmark Tests

- day, night, rain, blur, and occlusion subsets
- 720p and 1080p videos
- selected YOLO model sizes
- CPU and GPU execution
- frame-skip and sample-FPS trade-offs

## 14. Deployment Plan

### Local Prototype

```text
browser
  -> FastAPI
  -> SQLite
  -> local evidence directory
  -> in-process or Redis-backed worker
  -> local ML model files
```

### Containerized Prototype

```text
Docker Compose:
- api
- worker
- PostgreSQL
- Redis
- object storage or mounted evidence volume
```

Models should be mounted or copied into container images but not silently downloaded at runtime. A model manifest must list file hashes and versions.

## 15. Configuration

Use environment-specific configuration for:

- database connection
- queue connection
- storage location
- allowed upload types and maximum size
- model paths
- OCR engine
- confidence profiles
- evidence retention
- face-redaction behavior
- worker concurrency
- GPU selection

Scene geometry and thresholds should be stored as versioned database or file configuration, not embedded constants.

## 16. Implementation Phases

1. Create the API, database schema, source upload, and job lifecycle.
2. Add frame decoding, YOLO detection, and evidence storage.
3. Integrate ByteTrack and vehicle track persistence.
4. Implement helmet, red-light, wrong-way, lane/stop-line, and seat-belt modules.
5. Add OCR and uncertain-result handling.
6. Add nightly enhancement using the regression model.
7. Integrate RF/SVM experiments behind the classification interface.
8. Add scene configuration, reviewer workflow, metrics, and Docker setup.
9. Run benchmark datasets and document baseline and caveats.

## 17. Requirement Traceability

| Requirement | Backend Component |
|---|---|
| FR-01 video, camera, webcam input | Input adapter and upload API |
| FR-02 preprocessing | Preprocessing service |
| FR-03 YOLO detection | Detection service |
| FR-04 tracking | ByteTrack tracking service |
| FR-05 helmet | Helmet rule module |
| FR-06 red light | Red-light rule module |
| FR-07 wrong way | Direction rule module |
| FR-08 lane/stop line | Geometry rule module |
| FR-09 seat belt | Classification and driver-region module |
| FR-10 plate OCR | OCR service |
| FR-11 uncertain OCR | OCR status and review workflow |
| FR-12 enhancement model | Random Forest Regression service |
| FR-13 apply enhancement | Preprocessing pipeline |
| FR-14 RF/SVM experiments | Classification service and evaluation output |
| FR-15 evidence record | Candidate and evidence data model |
| FR-16 configurable scene | Versioned scene configuration |
| FR-17 reviewer decisions | Review API and status model |
