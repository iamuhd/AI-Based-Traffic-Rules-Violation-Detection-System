# Task 4: Tracking, Rules, and Evaluation

## Setup and tests

From the repository root, install the existing Task 3 runtime requirements and
the additional Task 4 dependencies:

```bash
python -m pip install -r YOLO_Baseline/requirements.txt
python -m pip install shapely pytest
python -m pytest -q src/tracking_and_rules/test_tracking_and_rules.py
```

The Task 4 tests use pytest. The night-comparison test mocks tracking so it
does not download model weights or require a GPU.

## Candidate event contract

`SpatialRuleEngine.evaluate()` returns `ViolationEvent` objects. These are
**unconfirmed violation candidates**, not findings of guilt or enforcement
decisions. `ViolationEvent.to_dict()` includes the candidate type, timestamp,
track number, bounding box, scene/rule identifiers and versions, and rule
metadata.
Its `candidate_status` is always `pending_review`; this is not a reviewer
decision.

Before persisting a candidate in the project workflow, downstream integration
must associate or add:

- processing-job and persistent vehicle-track identifiers
- plate text, OCR confidence, and an uncertainty/unavailable status
- source and annotated evidence-frame references
- detector/tracker model versions and the review status

Task 4 does not perform OCR, save evidence, or confirm/reject candidates.

## Evaluation scope

The default `benchmark` mode generates synthetic detections and checks
rule behavior, event-to-identity association, and tracker continuity. Its
precision/recall/F1 and identity-match metrics describe only those generated
scenarios; they are not real-world accuracy or robustness measurements. Use
`--mode video` for timing and tracking summaries on a video. Accuracy claims
require separately labeled footage and ground truth.
