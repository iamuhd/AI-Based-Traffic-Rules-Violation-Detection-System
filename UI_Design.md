# UI Design

## Document Purpose

This document defines the proposed user interface for the AI-Based Traffic Rules Violation Detection System. It is based on the requirements in `PRD_AI_Traffic_Violation_Detection.md` and provides the screen structure, component behavior, information hierarchy, and accessibility requirements for the academic prototype.

**Status:** Proposed design

**Primary user:** Authorized traffic reviewer

**Secondary users:** Project operator and evaluator

## 1. Product Principles

- Human review is always required for a violation.
- Evidence takes priority over automated confidence.
- Ambiguous OCR and detections remain visible and uncertain.
- The interface must explain the reason for each flagged violation.
- One screen should never imply that a candidate is an official enforcement record.
- The prototype should support recorded-video demonstrations even with no live camera.
- Privacy and redaction controls are visible and persistent.

## 2. User Roles

| Role | Main Actions |
|---|---|
| Traffic reviewer | Review evidence, confirm/reject candidates, add notes |
| Operator | Upload footage, choose scene, start jobs, monitor processing |
| Evaluator | Browse benchmarks and exported evaluation results |
| Administrator | Manage users and system settings |

Role-specific navigation can be combined for an academic demo, but authorization must still exist in the backend.

## 3. Information Architecture

```text
AI Traffic Review
├── Dashboard
├── Sources
│   ├── Upload or add source
│   └── Source detail
├── Processing Jobs
│   ├── Job queue/status
│   └── Job detail
├── Violation Review
│   ├── Candidate list
│   └── Review workspace
├── Scene Configuration
│   ├── Camera scenes
│   ├── Lane and stop-line editor
│   └── Threshold settings
├── Evaluations
│   ├── Detection and classification metrics
│   ├── OCR metrics
│   └── Robustness comparisons
└── Settings
    ├── Account
    ├── Privacy
    └── Model and system status
```

## 4. Visual Direction

Use a clean operations-dashboard style with restrained use of color.

| Element | Suggested Style |
|---|---|
| Base | Light neutral background; optional dark map/video workspace |
| Surface | White cards with subtle borders and no heavy shadows |
| Primary action | Dark navy or deep blue |
| Confirmed | Green |
| Rejected | Red or neutral gray |
| Pending | Amber |
| Uncertain OCR | Amber with question mark or dotted treatment |
| Critical warning | Red, but never the only visible indicator |
| Typography | System sans-serif or Inter/Roboto-compatible family |

Avoid excessive badges and animation. A progress indicator and status color may accompany text labels.

## 5. Dashboard

### Purpose

Give the operator or reviewer a fast summary of processing activity and work needing human attention.

### Layout

```text
+--------------------------------------------------------------+
| Logo / Name                                  Operator  Avatar |
+--------------------------------------------------------------+
| Summary cards                                                 |
| [Sources] [Running Jobs] [Pending Reviews] [Uncertain OCR]    |
+-----------------------------+--------------------------------+
| Active/Recent Jobs           | Violation Review Queue          |
| Job / Scene / Progress       | Type / Source / Confidence      |
| Status + Open                | Evidence thumbnail + Open       |
+--------------------------------------------------------------+
| Recent Evaluation Runs                                        |
+--------------------------------------------------------------+
```

### Required Information

- active and failed jobs
- pending candidates
- confirmed/rejected counts
- uncertain OCR cases
- newest source uploads
- evaluation status

Dashboard cards must link to filtered lists rather than acting as decorative totals.

## 6. Source Upload

### Upload Entry

Provide a drag-and-drop area plus a file picker.

Supported prototype inputs:

- recorded video
- existing camera footage
- webcam capture/session

The UI should also display:

- accepted formats
- maximum size
- upload progress
- file signature or validation status
- checksum after upload, if available

### Metadata Form

- source name
- source type
- scene configuration
- rights/permission confirmation
- optional location label
- optional retention period

No upload should proceed until the operator confirms that the footage was lawfully obtained or permitted for the project.

## 7. Processing Job Detail

### Layout

```text
+--------------------------------------------------------------+
| Job: [name]                         [Cancel] [Open Review]    |
| Status  Progress  Processed Frames  FPS  Elapsed Time         |
+--------------------------------------------------------------+
| +--------------------------+  +------------------------------+
| | Job Timeline             |  | Stage Metrics                |
| | Decode                   |  | Detection FPS                |
| | Enhance                  |  | Tracking                     |
| | Detect                   |  | OCR                          |
| | Track                    |  | Evidence                     |
| | Rules                    |  +------------------------------+
| | OCR                       |                                |
| +--------------------------+                                |
|                                                              |
| Candidate summary: [Helmet 3] [Seat belt 1] [Red light 2]    |
+--------------------------------------------------------------+
```

### States

- queued: show position and start time
- running: show progress and stage
- completed: show candidate and metric summary
- partial: show processed-frame count and failure details
- failed: show an understandable error and retry action
- cancelled: show cancellation reason

Do not expose raw stack traces in the main UI.

## 8. Violation Candidate List

### Filters

- violation type
- pending/confirmed/rejected
- source
- scene
- date/time range
- OCR status
- confidence range
- track ID

### Table Columns

| Column | Content |
|---|---|
| Evidence | Small redacted thumbnail |
| Type | Violation name |
| Source | Source name or ID |
| Timestamp | Video timestamp |
| Confidence | Score plus label |
| Plate | Text, status, and uncertainty |
| Vehicle | Track ID |
| Status | Pending/confirmed/rejected |

Use a table on wide screens and expandable cards on small screens.

## 9. Review Workspace

The review workspace is the central decision screen. It should present evidence and candidate details without visually overstating the result.

### Layout

```text
+--------------------------------------------------------------+
| Back to Review Queue                  [Previous] [Next]       |
+------------------------------+-------------------------------+
| Annotated Evidence Viewer    | Candidate Details             |
|                              | Helmet / Red-light / etc.     |
| [frame] [vehicle crop]       | Timestamp                     |
| [plate crop]                 | Track ID                      |
| Playback controls            | Confidence                    |
|                              | Rule explanation              |
|                              | Plate status                  |
|                              | Scene/configuration version   |
+------------------------------+-------------------------------+
| Review Decision                                              |
| (o) Confirm  (o) Reject                                      |
| Notes                                                        |
| [Cancel] [Save Decision]                                     |
+--------------------------------------------------------------+
```

### Evidence Viewer

The viewer should support:

- annotated frame
- vehicle crop
- plate crop
- 5-second or 10-second context around the event, when available
- frame navigation
- zoom
- redacted and original-evidence mode for authorized users
- evidence checksum or source provenance

### Rule Explanation

Show a plain-language explanation, for example:

> The vehicle crossed the configured stop line at 00:43.120 while the scene was marked red. The track continued for 18 frames and passed the confidence threshold.

The explanation must include enough context to distinguish a candidate from a confirmed violation.

### Decision Controls

The confirm/reject actions must:

- require a selected decision
- allow optional notes
- show a warning before final save
- record reviewer identity and timestamp
- update status immediately
- prevent non-reviewers from submitting decisions

Use labels `Confirm candidate` and `Reject candidate` rather than `Issue penalty`.

## 10. Scene Configuration

### Scene Editor

The scene editor uses a representative source frame as the drawing canvas.

Tools:

- lane polygon
- stop line
- allowed direction arrow
- traffic-light location
- vehicle/driver region helper
- threshold form

### Workflow

1. Select or create a scene.
2. Upload or select a reference frame.
3. Draw lane and stop-line regions.
4. Set allowed direction.
5. Set confidence and track-length thresholds.
6. Preview on sample footage.
7. Save a new immutable scene version.

The editor must not allow silent changes to a scene used by existing jobs. Updating geometry creates a new version.

### Configuration Display

Show:

- scene name and version
- camera/source association
- active/inactive status
- configured regions
- threshold values
- last updated user and time

## 11. Evaluations

### Evaluation Summary

Present:

- dataset name and split
- model and version
- day/night/challenge condition
- metric cards
- confusion matrix
- confidence-threshold chart
- original versus enhanced night-footage comparison
- FPS

### Required Views

- object detection
- RF/SVM classification comparison
- OCR character and full-plate accuracy
- violation candidate false alarms
- robustness conditions

Because the PRD has no numeric targets, the UI should label all targets as `Baseline pending` until defined.

## 12. System Status and Settings

Display:

- model availability
- model and dataset versions
- database status
- queue status
- storage status
- GPU availability
- worker count
- application version

System status should be non-destructive and restricted to authorized roles.

## 13. Responsive Behavior

### Desktop

Use a persistent left navigation and a wide review workspace.

### Tablet

Collapse navigation to a drawer and stack evidence above candidate details.

### Mobile

- preserve candidate list and review actions
- use cards instead of tables
- stack media controls, details, and review controls
- keep confirm/reject controls visible after scrolling
- do not expose full original footage unless authorized

Video review on small screens remains secondary to confirmation or rejection.

## 14. Component Library

Reuse a small set of components:

- `AppShell`
- `StatusBadge`
- `SummaryCard`
- `DataTable`
- `FilterBar`
- `UploadDropzone`
- `JobProgress`
- `EvidenceViewer`
- `AnnotatedImage`
- `PlateResult`
- `RuleExplanation`
- `ReviewDecision`
- `SceneCanvas`
- `MetricCard`
- `ComparisonChart`
- `EmptyState`
- `ErrorState`

Components must receive typed view models and must not directly call ML services.

## 15. Interaction and State Rules

### Loading

Use skeletons for table and detail loads. Processing status updates should replace progress rather than repeatedly resetting the page.

### Empty State

Each list must explain:

- why it is empty
- what action created the list
- a relevant navigation action

### Error State

Show a visible error, safe context, and retry or support action. Do not show model stack traces.

### Unsaved State

Scene edits and review notes must warn before navigation if unsaved.

### Confirmation

Destructive or irreversible actions require confirmation. Confirming/rejecting a candidate should use a decision-specific modal or inline warning.

## 16. Accessibility

- Keep a logical keyboard order.
- Provide visible focus indicators.
- Use text labels alongside every status color.
- Maintain WCAG 2.1 AA color contrast.
- Add descriptive alt text or text summaries for evidence thumbnails.
- Make evidence video controls keyboard accessible.
- Associate form labels and validation errors with inputs.
- Announce job progress changes to assistive technology without flooding updates.
- Ensure scene canvas geometry is supported by an accessible data table or coordinate form.
- Never rely on sound or color for a violation type or result.

## 17. Privacy and Redaction

### Default Prototype Behavior

- face blurring enabled for public demo evidence
- full source hidden behind authorized access
- plate text visible only to authorized users
- uncertain OCR shown with a clear `uncertain` label

### UI Controls

- blur toggle for users authorized to view evidence
- redacted copy/download
- retention label
- review provenance
- no public share link

A UI toggle must not bypass backend authorization.

## 18. Data Display Rules

- Format timestamps as `mm:ss.mmm` for video and UTC for review actions.
- Round confidence scores consistently to two decimal places.
- Label every automated result as `candidate`, `detected`, or `uncertain`.
- Never label a candidate as `issued`, `penalty`, or `verified`.
- Show plate OCR text and status separately.
- Show source and scene versions alongside results.

## 19. Notification Rules

Useful notifications:

- upload complete
- processing complete
- processing partial or failed
- pending-review count assigned
- scene configuration saved

Avoid browser notifications for every frame or violation. Use in-app badges and job progress.

## 20. Error and Edge Cases

| Case | UI Behavior |
|---|---|
| Unsupported file | Explain accepted formats and stop upload |
| OCR unreadable | Label plate uncertain/unavailable |
| Missing scene | Require scene selection before job |
| No detections | Show no violation candidates without implying success |
| Night enhancement disabled | State original frame processing |
| Partial job | Display partial status and missing frame range |
| No evidence | Show metadata and reason |
| Unauthorized evidence | Hide image and plate text |
| Unsaved scene edit | Warn before leaving |

## 21. Prototype Screens

Minimum demonstrable screens:

1. login or local role selection
2. dashboard
3. upload/source screen
4. job detail
5. candidate list
6. review workspace
7. scene configuration
8. evaluation summary

A working demo can combine role selection and local authentication for the course prototype, while preserving the backend role model.

## 22. Acceptance Criteria

- A user can upload a video and start a processing job.
- A user can follow job progress and identify completed or partial results.
- A reviewer can filter and open violation candidates.
- Evidence shows annotated frame, vehicle context, and plate crop.
- Candidate details clearly show timestamps, confidence, track ID, and rule explanation.
- Reviewer decision records status, identity, timestamp, and notes.
- OCR ambiguity is represented as uncertain and never as a penalty.
- Scene changes create a new version and do not alter completed jobs.
- Evaluation metrics and conditions are readable.
- The interface meets keyboard and text contrast requirements.
- Unauthorized evidence is inaccessible.
