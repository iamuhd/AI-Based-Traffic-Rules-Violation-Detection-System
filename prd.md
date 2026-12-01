# Product Requirements Document (PRD)

**Project Title:** AI-Based Traffic Rules Violation Detection System  
**Subtitle:** An Improved Approach Using Machine Learning and Computer Vision  
**Version:** 1.0  
**Date:** December 1, 2026  
**Academic Context:** BS Artificial Intelligence — Machine Learning Lab (Open-Ended Lab)  
**Institution:** Iqra University  
**Instructor:** Sir Shahid Mehmood  
**Project Team:**  
- Xavier Rock (71340)  
- Umair Hassan (71371)  
- Malik Faizan Ali (71430)  
- Huzaifa Mehmood (71333)  
- Muhammad Awais (71428)  
- Taha Akbar Khan (71350)  
- Akash Kumar (71861)  

---

## 1. Executive Summary & Vision

### 1.1 Product Overview
The **AI-Based Traffic Rules Violation Detection System** is an end-to-end computer vision and machine learning decision-support prototype designed to automate road traffic monitoring and violation enforcement. Tailored specifically to address the complexities of **Pakistani road conditions** (high traffic density, heterogeneous vehicle types, varying lighting, and diverse license plate formats), the system ingests live or pre-recorded traffic video feeds to detect, track, classify, and log five primary traffic infractions alongside automated Optical Character Recognition (OCR) and adaptive nighttime image enhancement.

### 1.2 Product Vision
To reduce road accidents, traffic congestion, and manual enforcement fatigue by delivering a reliable, automated, human-in-the-loop traffic surveillance pipeline that accurately flags violations and organizes verifiable evidence in real time or near real time.

---

## 2. Problem Statement & Background

### 2.1 Current Pain Points
1. **Manual Monitoring Fatigue:** Traditional traffic enforcement relies heavily on manual observation by traffic wardens or human operators reviewing CCTV feeds, resulting in limited coverage, delayed responses, and human error.
2. **Narrow Violation Scope:** Existing basic automated setups typically isolate a single infraction (e.g., speed cameras) rather than evaluating multiple concurrent behavioral violations.
3. **Low-Light Degradation:** Nighttime and poorly lit urban intersections suffer from low contrast, headlight glare, and motion blur, causing standard object detectors and plate readers to fail.
4. **Inconsistent Vehicle Identity:** Without robust multi-object tracking across frames, systems either fail to measure directional trajectories (wrong-way driving) or generate duplicate violation alerts for the same vehicle.
5. **Unstructured Evidence Handling:** Gathering visual proof, cropping license plates, and logging timestamps manually creates bottlenecks in issuing challans (tickets).

### 2.2 Proposed Solution
An integrated multi-stage AI pipeline combining **Ultralytics YOLO** (object detection), **Random Forest & SVM** (secondary classification), **ByteTrack** (multi-object tracking), **Random Forest Regression** (adaptive Gamma + CLAHE nighttime enhancement), **EasyOCR/PaddleOCR** (plate extraction), and a **Streamlit/Flask + SQLite/PostgreSQL** evidence management dashboard.

---

## 3. Target Audience & User Personas

1. **Traffic Control Operators / Reviewers (Primary End-Users):**
   - *Needs:* A clean dashboard to inspect flagged violations, filter by violation type or date, verify cropped license plate text against raw video frames, and approve or dismiss alerts.
2. **System Administrators / Calibration Engineers:**
   - *Needs:* Tools to configure virtual Region of Interest (ROI) zones (stop lines, lane boundaries, allowed travel vectors) per camera angle and adjust confidence thresholds.
3. **Academic Evaluators & Research Team (Stakeholders):**
   - *Needs:* Reproducible metrics (`mAP`, `F1-score`, `FPS`, `OCR accuracy`, day vs. night comparative benchmarks) demonstrating technical rigor for the BS AI Machine Learning Lab OEL.

---

## 4. Scope & Features

### 4.1 In-Scope (MVP for 8-Week Timeline)
- **Multi-Source Video Ingestion:** Support for static traffic video files (`.mp4`, `.avi`), webcam feeds, and simulated CCTV streams.
- **Adaptive Nighttime Preprocessing:** Automated low-light detection triggering a Random Forest Regressor to dynamically predict optimal Gamma ($\gamma$) and CLAHE clip-limit parameters.
- **Core Object Detection:** Real-time detection of vehicles (cars, motorcycles, trucks, rickshaws/buses), riders, helmets, traffic lights (red/yellow/green states), and license plates.
- **Secondary ML Classification:** Exploratory and comparative classification using Random Forest (RF) and Support Vector Machine (SVM) on extracted visual/geometric features (e.g., driver seat-belt presence, vehicle sub-categorization).
- **Multi-Object Tracking:** Persistent ID assignment across frames using ByteTrack to prevent duplicate violation logging and compute velocity/direction vectors.
- **Five Violation Detection Engines:**
  1. Riding without a helmet (motorcyclists).
  2. Not wearing a seat belt (four-wheeler drivers).
  3. Red-light crossing (stop-line breach during red signal phase).
  4. Wrong-way driving (trajectory opposing configured lane vector).
  5. Lane / stop-line encroachment violation.
- **Automated License Plate Recognition (ALPR):** Plate localization, perspective/contrast preprocessing, and text extraction via EasyOCR or PaddleOCR.
- **Evidence Database & Web Dashboard:** Persistent storage of violation snapshots, cropped plates, OCR strings, confidence scores, and timestamps with a filterable UI for human verification.

### 4.2 Out-of-Scope
- Autonomous legal issuance of fines/challans without human operator sign-off.
- High-speed radar/LiDAR speed estimation (unless derived purely as a secondary pixel-displacement estimate).
- Direct integration with national excise/vehicle registration databases (PRAL/Excise APIs) due to academic data-access boundaries.

---

## 5. Functional Requirements

### FR-1: Video Input & Region of Interest (ROI) Configuration
- **FR-1.1:** The system shall accept standard video formats (`MP4`, `AVI`, `MKV`) and live webcam streams via OpenCV.
- **FR-1.2:** Operators/developers shall be able to define polygonal zones and line coordinates per camera scene for:
  - Stop lines
  - Lane boundaries
  - Allowed directional vectors ($\vec{v}_{\text{lane}}$)
  - Traffic signal bounding regions

### FR-2: Adaptive Nighttime Image Enhancement
- **FR-2.1:** For each incoming frame, the system shall compute luminance and contrast statistical features (e.g., mean pixel intensity $\mu$, standard deviation $\sigma$, histogram skewness, Michelson contrast).
- **FR-2.2:** When mean brightness falls below a defined threshold ($T_{\text{night}}$), a trained **Random Forest Regression** model shall predict optimal enhancement parameters: Gamma correction value ($\gamma$) and CLAHE parameters (`clipLimit`, `tileGridSize`).
- **FR-2.3:** The predicted Gamma and CLAHE transformations shall be applied prior to passing the frame to the YOLO detector.

### FR-3: Object Detection & Secondary Classification
- **FR-3.1:** An **Ultralytics YOLO** model shall detect classes: `car`, `motorcycle`, `bus/truck`, `rider`, `helmet`, `no_helmet`, `traffic_light_red`, `traffic_light_green`, and `license_plate`.
- **FR-3.2:** For cropped regions requiring fine-grained attribute classification (such as driver windshield ROIs for seat-belt detection or ambiguous vehicle types), feature vectors (HOG, color histograms, or CNN embeddings) shall be evaluated using **Random Forest** and **SVM** classifiers.

### FR-4: Multi-Object Tracking
- **FR-4.1:** Detected vehicles and riders shall be passed to **ByteTrack** to maintain unique `track_id` values across consecutive frames, handling brief occlusions common in dense Pakistani traffic.
- **FR-4.2:** Each `track_id` shall maintain a historical buffer of centroid coordinates $(x_t, y_t)$ over the last $N$ frames to calculate movement vectors and state transitions.
- **FR-4.3:** Once a specific violation type is logged for a given `track_id`, the system shall suppress duplicate alerts for that same `track_id` and violation pair.

### FR-5: Traffic Rule Violation Logic
- **FR-5.1 (Helmet Violation):** Triggered when a `rider` bounding box overlaps with a `motorcycle` bounding box, and no `helmet` bounding box is associated with the upper head region of the rider across $k$ consecutive frames.
- **FR-5.2 (Seat-Belt Violation):** Triggered when a tracked `car` passes through a designated frontal inspection zone and the driver ROI is classified as `no_seatbelt` by the RF/SVM/YOLO classifier above confidence threshold $\tau_{\text{sb}}$.
- **FR-5.3 (Red-Light Crossing):** Triggered when the active traffic signal state is `RED` and a tracked vehicle's bottom-center anchor point crosses the configured stop-line segment from the approach side to the intersection side.
- **FR-5.4 (Wrong-Way Driving):** Triggered when the cosine similarity between a vehicle's displacement vector $\vec{d} = (x_t - x_{t-n}, y_t - y_{t-n})$ and the lane's permitted direction vector $\vec{v}_{\text{lane}}$ falls below a negative threshold (e.g., $\cos\theta < -0.7$) for at least $m$ frames.
- **FR-5.5 (Lane / Stop-Line Violation):** Triggered when a vehicle halts over a stop-line polygon during a red signal or crosses solid lane-divider boundaries illegally.

### FR-6: Number Plate Localization & OCR
- **FR-6.1:** Upon violation trigger, the system shall crop the associated `license_plate` bounding box (selecting the sharpest/highest-confidence frame in the vehicle's track history).
- **FR-6.2:** The cropped plate shall undergo grayscale conversion, bilateral denoising, adaptive thresholding, and deskewing before being passed to **EasyOCR** or **PaddleOCR**.
- **FR-6.3:** Extracted text shall be post-processed using regex heuristics tailored to Pakistani license plate patterns (e.g., `[A-Z]{2,3}-\d{2,4}`) and stored alongside an OCR confidence score.

### FR-7: Evidence Storage & Review Dashboard
- **FR-7.1:** All confirmed violations shall be written to a relational database (**SQLite** for local prototype / **PostgreSQL** for scalable deployment) containing:
  - `violation_id` (Primary Key)
  - `track_id`
  - `violation_type` (Enum)
  - `timestamp` (ISO-8601)
  - `plate_text` & `ocr_confidence`
  - `full_frame_path` & `plate_crop_path`
  - `verification_status` (`Pending`, `Verified`, `False Positive`)
- **FR-7.2:** A web dashboard built in **Streamlit** or **Flask** shall allow reviewers to:
  - View summary KPIs (total violations, breakdown by category, day vs. night counts).
  - Filter records by violation type, date/time, or license plate text.
  - Inspect full evidence images alongside zoomed plate crops and manually edit misread OCR text.

---

## 6. Non-Functional Requirements

- **NFR-1 (Performance / Latency):** Achieve a minimum processing throughput of **15–25 FPS** on GPU-accelerated hardware (Google Colab T4 / Kaggle GPU) and graceful frame-skipping support for CPU inference.
- **NFR-2 (Accuracy & Reliability):**
  - Object Detection (`mAP@0.5`): $\ge 80\%$ across primary classes.
  - Violation Detection Precision: $\ge 85\%$ to minimize false alarms.
  - Number Plate OCR Character Accuracy: $\ge 85\%$ on clear daytime frames and $\ge 70\%$ on enhanced nighttime frames.
- **NFR-3 (Usability):** Dashboard UI must load violation records within $< 2$ seconds and allow single-click verification by non-technical operators.
- **NFR-4 (Privacy & Ethics):** Restrict database access via authentication; support optional Gaussian face/bystander blurring on stored evidence snapshots; strictly enforce human-in-the-loop review before any punitive action.
- **NFR-5 (Modularity):** Each pipeline stage (Enhancement, Detection, Tracking, Rules, OCR, Storage) must be decoupled into clean Python modules so individual models (e.g., `YOLOv8n` vs. `YOLOv8s`, `RF` vs. `SVM`) can be swapped and benchmarked easily.

---

## 7. System Architecture & Data Pipeline

```text
[Video Feed / CCTV / Webcam]
             │
             ▼
[Frame Sampler & Nighttime Analyzer] ──(Low Light?)──► [RF Regressor] ──► [Gamma + CLAHE]
             │                                                                   │
             └─────────────────────────(Daytime)─────────────────────────────────┤
                                                                                 ▼
                                                                 [Ultralytics YOLO Detector]
                                                                 (Vehicles, Riders, Helmets,
                                                                  Signals, License Plates)
                                                                                 │
                                           ┌─────────────────────────────────────┤
                                           ▼                                     ▼
                            [RF / SVM Secondary Classifier]              [ByteTrack Tracker]
                            (Seat-belt / Fine-grained ROI)               (Persistent Track IDs)
                                           │                                     │
                                           └──────────────────┬──────────────────┘
                                                              ▼
                                                [Rule-Based Violation Engine]
                                                (Helmet, Seat-belt, Red-light,
                                                 Wrong-way, Lane/Stop-line)
                                                              │
                                                     (Violation Flagged?)
                                                              │ Yes
                                                              ▼
                                                [Plate Crop + Image Cleanup]
                                                              │
                                                              ▼
                                                 [EasyOCR / PaddleOCR Engine]
                                                              │
                                                              ▼
                                              [SQLite / PostgreSQL Database]
                                                              │
                                                              ▼
                                              [Streamlit / Flask Dashboard]
```

---

## 8. Data Strategy & Dataset Requirements

1. **Public Datasets (Academic Use):**
   - *Traffic & Vehicles:* COCO, BDD100K, or UA-DETRAC subsets.
   - *Helmets & Riders:* Open-source motorcycle helmet detection datasets (e.g., Roboflow Universe).
   - *Seat Belts:* Public driver seat-belt classification datasets.
   - *License Plates:* Pakistani License Plate datasets (Kaggle / Roboflow) covering Sindh, Punjab, KPK, and Islamabad plate styles.
2. **Local Data Collection:**
   - Capture ethically permitted local traffic video samples representing Pakistani road dynamics (motorcycles weaving, rickshaws, mixed lighting).
3. **Annotation & Splitting:**
   - Label bounding boxes and classification crops using **Roboflow**, **LabelImg**, or **CVAT**.
   - Enforce a strict **70% Train / 15% Validation / 15% Test** split, ensuring separate test subsets for **Daytime**, **Nighttime**, and **Occluded/Crowded** scenarios.

---

## 9. Evaluation Plan & Success Metrics

| Evaluation Area | Target Metrics | Benchmark Methodology |
| :--- | :--- | :--- |
| **Object Detection** | Precision, Recall, F1-score, `mAP@0.5` | Evaluated on held-out test set across all YOLO classes. |
| **RF vs. SVM Classification** | Accuracy, Precision, Recall, F1-score, Confusion Matrix | Side-by-side comparison on seat-belt and vehicle feature classification tasks. |
| **Violation Logic** | True Positive Rate (TPR), False Alarm Rate (FAR) | Manual ground-truth audit of sample test clips covering all 5 infractions. |
| **Number Plate OCR** | Character Error Rate (CER), Full-Plate Exact Match % | Evaluated on cropped ground-truth plates before and after preprocessing. |
| **Night Enhancement** | PSNR, SSIM, and downstream `mAP@0.5` delta ($\Delta\text{mAP}$) | Paired evaluation comparing raw night frames vs. RF-predicted Gamma+CLAHE frames. |
| **System Speed** | End-to-end Frames Per Second (FPS) | Measured across pipeline stages on Colab/Kaggle GPU and local CPU. |

---

## 10. Project Milestones & 8-Week Roadmap

| Week | Phase | Key Deliverables |
| :--- | :--- | :--- |
| **Week 1** | **Discovery & Scoping** | Literature review, finalized ROI/rule definitions, environment setup. |
| **Week 2** | **Data Engineering** | Public dataset aggregation, local footage collection, cleaning, and annotation. |
| **Week 3** | **Core Modeling** | Ultralytics YOLO training + initial Random Forest & SVM classification experiments. |
| **Week 4** | **Tracking & Rules** | ByteTrack integration + mathematical implementation of all 5 violation rules. |
| **Week 5** | **OCR & Night Module** | Plate preprocessing + EasyOCR/PaddleOCR pipeline; RF Regressor for Gamma/CLAHE. |
| **Week 6** | **Full-Stack Integration** | SQLite/PostgreSQL schema setup, Streamlit/Flask dashboard, end-to-end pipeline wiring. |
| **Week 7** | **Testing & Tuning** | Quantitative evaluation (Day vs. Night), threshold tuning, false-positive reduction. |
| **Week 8** | **Documentation & Demo** | Final OEL technical report, live prototype demonstration, and presentation. |

---

## 11. Risks, Limitations & Mitigations

| Risk / Limitation | Impact | Mitigation Strategy |
| :--- | :--- | :--- |
| **Scarcity of Labeled Pakistani Night Footage** | Lower night detection and plate OCR accuracy. | Combine augmented public datasets with synthetic low-light transformations and targeted local captures. |
| **Heavy Traffic Occlusion** | Tracker ID switches or missed helmet/plate detections. | Use ByteTrack's low-score detection association and select the highest-confidence frame across a vehicle's entire track for OCR. |
| **Compute / GPU Constraints** | Low FPS during real-time inference. | Utilize lightweight model variants (`YOLOv8n` / `YOLOv8s`), batch processing, and Google Colab/Kaggle GPUs. |
| **Seat-Belt Visibility Through Windshield Glare** | False positives on seat-belt violations. | Restrict seat-belt checks to high-confidence frontal camera angles and flag uncertain predictions for human review. |
| **Over-Enhancement Noise in Night Scenes** | CLAHE amplifying sensor noise in pitch-dark areas. | Constrain RF Regressor output bounds (`clipLimit` and $\gamma$ ranges) and validate against raw frame `mAP`. |

---

## 12. Ethical, Legal & Governance Compliance

- **Decision-Support Only:** This system is strictly an academic engineering prototype designed to assist human operators. No automated enforcement or legal penalty shall occur without verification by an authorized human reviewer.
- **Data Privacy:** All test footage will be sourced from public datasets or recorded with explicit permission. Stored evidence images will reside in a restricted local database, with optional face-blurring applied to non-violating bystanders.
- **Algorithmic Transparency:** All limitations, false-positive rates, and lighting sensitivities will be transparently documented in the final evaluation report.