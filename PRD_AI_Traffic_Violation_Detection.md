# Product Requirements Document (PRD)

## AI-Based Traffic Rules Violation Detection System

*An Improved Approach Using Machine Learning and Computer Vision*

| Project Information | Details |
|---|---|
| **Course** | Machine Learning Lab (Open Ended Lab) |
| **Program** | BS AI, Iqra University |
| **Instructor** | Sir Shahid Mehmood |
| **Document status** | Draft v1.0 |
| **Project duration** | 8 weeks |

| S. No. | Team Member | Roll Number |
|---|---|---|
| 1 | Xavier Rock | 71340 |
| 2 | Umair Hassan | 71371 |
| 3 | Malik Faizan Ali | 71430 |
| 4 | Huzaifa Mehmood | 71333 |
| 5 | Muhammad Awais | 71428 |
| 6 | Taha Akbar Khan | 71350 |
| 7 | Akash Kumar | 71861 |

---

## 1. Overview

This project is an academic decision-support prototype that analyzes traffic video, detects multiple traffic rule violations, and reads vehicle number plates. It combines YOLO-based object detection, ByteTrack tracking, Random Forest and SVM classification, OCR, and a Random Forest Regression model that improves nighttime footage. The project focuses on road conditions and traffic patterns found in Pakistan.

The system is **not** an autonomous legal authority. Every flagged violation must be reviewed by an authorized person before any official action is taken.

## 2. Problem Statement

- Manual traffic monitoring needs heavy human effort and is affected by fatigue and limited coverage.
- Existing approaches may cover only selected violation types and often need manual review.
- Detection performance drops in low light, on crowded roads, and when number plates are unclear.
- Vehicle identity is not always maintained consistently across video frames.

## 3. Goals and Non-Goals

### 3.1 Goals

1. Detect five violations in one workflow: helmet, seat belt, red light, wrong way, and lane/stop-line.
2. Detect vehicles and traffic-related objects using a YOLO-based model.
3. Explore Random Forest and SVM for suitable vehicle/object classification tasks.
4. Track vehicles across frames with consistent IDs using ByteTrack.
5. Recognize vehicle number plates using OCR.
6. Improve nighttime images by predicting Gamma Correction and CLAHE settings with Random Forest Regression.
7. Evaluate the system using detection, classification, recognition, and speed metrics.

### 3.2 Non-Goals

- Real enforcement, penalties, or e-challan generation.
- Production deployment or hardware camera integration.
- Autonomous decisions without human review.
- Guaranteed accuracy in every weather and lighting condition.

## 4. Users and Stakeholders

| User | Need |
|---|---|
| **Traffic reviewer (authorized person)** | Review flagged violations with evidence and confirm or reject them. |
| **Instructor / evaluators** | See a working demo, a report, and measurable results. |
| **Project team (developers)** | A modular pipeline in which models and settings can be swapped and tested. |

## 5. Scope

**In scope:** video, recorded, and webcam input; preprocessing; object detection; RF/SVM classification experiments; vehicle tracking; rule-based violation logic; number plate OCR; nighttime enhancement; evaluation; demonstration.

**Out of scope:** city-wide live deployment, integration with legal or registration databases, and fine or penalty processing.

## 6. Functional Requirements

Priority: **P0** = must have, **P1** = should have, **P2** = nice to have.

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Accept recorded video, traffic camera footage, or webcam input. | P0 |
| FR-02 | Resize frames and apply noise, brightness, or contrast adjustment when required. | P0 |
| FR-03 | YOLO model detects vehicles, riders, helmets, and traffic lights. | P0 |
| FR-04 | ByteTrack assigns and maintains a unique ID for each vehicle across frames. | P0 |
| FR-05 | Helmet violation: identify a motorcycle rider and check whether a helmet is detected. | P0 |
| FR-06 | Red-light violation: flag a vehicle crossing the defined stop line while the signal is red. | P0 |
| FR-07 | Wrong-way violation: compare tracked movement direction with the allowed lane direction. | P0 |
| FR-08 | Lane/stop-line violation: check vehicle position against configured lane boundaries and stop-line regions. | P1 |
| FR-09 | Seat-belt violation: classify whether a seat belt is visible in the driver region. | P1 |
| FR-10 | Detect and crop the plate region, preprocess it, and extract text with EasyOCR or PaddleOCR. | P0 |
| FR-11 | Mark low-confidence OCR results as uncertain and retain them for review. | P1 |
| FR-12 | Random Forest Regression predicts Gamma and CLAHE settings from image brightness and contrast features. | P1 |
| FR-13 | Apply the predicted settings to nighttime frames before object detection. | P1 |
| FR-14 | Explore Random Forest and SVM on selected vehicle/object features and compare their results. | P1 |
| FR-15 | Record each violation with type, timestamp, vehicle ID, plate text, and evidence frame. | P0 |
| FR-16 | Make stop lines, lane boundaries, and allowed directions configurable per camera scene. | P0 |
| FR-17 | Allow a reviewer to confirm or reject flagged violations. | P2 |

## 7. Non-Functional Requirements

- **Performance:** near real-time processing is the target; FPS will be measured and reported. A lightweight YOLO variant will be used.
- **Accuracy vs. speed:** the trade-off between detection accuracy and processing time will be documented.
- **Robustness:** separate tests for day, night, rain, blur, and partial occlusion.
- **Modularity:** detection, tracking, rules, OCR, and enhancement can each be replaced and tested independently.
- **Reproducibility:** code and models are documented and can run on Google Colab or Kaggle.
- **Privacy and security:** stored images, plates, and timestamps are protected; access is limited; faces are blurred where appropriate.

## 8. System Workflow

| Step | Process | Purpose |
|---|---|---|
| 1 | Input | Traffic camera video, recorded footage, or webcam footage provides frames for analysis. |
| 2 | Preprocessing | Resize frames and apply noise, brightness, or contrast adjustments when required. |
| 3 | Night enhancement | Random Forest Regression predicts Gamma Correction and CLAHE settings for nighttime frames. |
| 4 | Object detection | YOLO detects vehicles, riders, helmets, and traffic lights. |
| 5 | Classification | Random Forest and SVM classify selected detected objects or features. |
| 6 | Tracking | ByteTrack maintains vehicle IDs across frames. |
| 7 | Violation analysis | Rule-based logic is applied to tracked objects and configured road regions. |
| 8 | Number plate OCR | Detect and crop the plate, preprocess it, and extract the registration text. |
| 9 | Output | Flagged violations with evidence are passed to a human reviewer. |

## 9. Violation Detection Logic

| Violation | Detection Logic (Proposed) |
|---|---|
| **Helmet** | Identify a motorcycle rider and determine whether a helmet is detected on the rider. |
| **Seat belt** | Analyze the driver region to classify whether a seat belt is visible. |
| **Red-light crossing** | Flag a vehicle crossing the defined stop line while the traffic signal is red. |
| **Wrong-way driving** | Compare the vehicle's tracked movement direction with the allowed lane direction. |
| **Lane / stop-line** | Check vehicle position against configured lane boundaries and stop-line regions. |

**Nighttime enhancement:** the Random Forest Regression model uses image characteristics such as brightness and contrast measurements to predict enhancement settings. These are applied through Gamma Correction and CLAHE before object detection. Effectiveness is checked by comparing detection performance on original and enhanced nighttime frames.

## 10. Data Requirements

- Public datasets for vehicles, helmets, number plates, and traffic scenes, where licenses permit academic use.
- Permitted local traffic footage, if available, to represent Pakistani road conditions.
- Annotation of relevant objects and violation examples using Roboflow, LabelImg, or CVAT.
- Day and night samples, and where possible rain, blur, and partial occlusion.
- Training, validation, and test splits for fair evaluation; data augmentation for limited labeled data.

## 11. Technology Stack

| Area | Tools / Technologies |
|---|---|
| **Programming language** | Python |
| **Computer vision** | OpenCV |
| **Object detection** | Ultralytics YOLO |
| **Machine learning** | Scikit-learn (Random Forest, SVM, Random Forest Regression) |
| **Tracking** | ByteTrack |
| **OCR** | EasyOCR or PaddleOCR |
| **Image enhancement** | Gamma Correction and CLAHE (OpenCV) |
| **Annotation** | Roboflow, LabelImg, or CVAT |
| **Model training** | Google Colab or Kaggle GPU |

## 12. Success Metrics and Evaluation

| Area | Metric / Method | Target |
|---|---|---|
| **Object detection** | Precision, Recall, F1-score, mAP@0.5 | To be set after baseline |
| **Classification (RF/SVM)** | Accuracy, Precision, Recall, F1-score | To be set after baseline |
| **Violation detection** | Correct detections and false alarms | To be set after baseline |
| **Number plate OCR** | Character-level and full-plate accuracy | To be set after baseline |
| **Processing speed** | Frames per second (FPS) | To be set after baseline |
| **Night enhancement** | Image quality and detection metrics before vs. after enhancement | Improvement over original frames |
| **Robustness** | Separate tests for day, night, and challenging footage | Results reported per condition |

*The proposal does not specify numeric targets. They will be finalized after baseline experiments in Weeks 3 and 4.*

## 13. Project Timeline

| Week | Planned Activity |
|---|---|
| 1 | Literature review, study of existing approaches, and project scope finalization. |
| 2 | Dataset collection, cleaning, and annotation. |
| 3 | YOLO setup and training; initial RF/SVM classification experiments. |
| 4 | ByteTrack integration and implementation of violation rules. |
| 5 | Number plate detection and OCR; nighttime enhancement model. |
| 6 | System integration. |
| 7 | Testing, evaluation, comparison, and improvements. |
| 8 | Final report, demonstration, and presentation. |

## 14. Deliverables

- A working prototype that analyzes traffic video and flags selected violations.
- Trained or configured models and project source code.
- Vehicle tracking and number plate OCR integration.
- Nighttime image-enhancement module using predicted Gamma Correction and CLAHE settings.
- An evaluation report comparing results across test conditions.
- Final report and presentation.

## 15. Risks and Mitigations

| Risk / Limitation | Proposed Mitigation |
|---|---|
| **Limited labeled local data** | Use permitted public datasets, careful annotation, and data augmentation. |
| **Limited GPU resources** | Use a lightweight YOLO model and available Colab/Kaggle GPU resources. |
| **Unclear number plates** | Use image preprocessing and OCR confidence checks; retain uncertain cases for review. |
| **False positive detections** | Tune confidence thresholds and require human verification before enforcement. |
| **Night enhancement may not help every scene** | Evaluate settings on held-out night footage and compare before and after enhancement. |
| **Privacy concerns** | Use footage only with permission, protect stored data, and blur faces where appropriate. |

## 16. Ethical and Legal Considerations

- The system is an academic decision-support prototype, not an autonomous legal authority.
- A detected violation must be reviewed by an authorized person before any official action.
- Only lawfully obtained or permitted footage may be used.
- Stored images, number plates, and timestamps must be protected and access limited.
- System errors and possible bias must be reported honestly.

## 17. Complexity and Open-Ended Nature

- **Depth of knowledge:** machine learning, deep learning, computer vision, tracking, and OCR.
- **Conflicting requirements:** higher detection accuracy may need more processing time and compute.
- **Unpredictable conditions:** lighting, weather, camera angle, traffic density, and occlusion vary.
- **Multiple solution paths:** different YOLO versions, classifiers, tracking settings, and enhancement methods can be tested.
- **Interdependence:** detection quality affects tracking, violation decisions, and plate recognition.
- **Social and legal considerations:** privacy, fairness, and false detections.

## 18. Open Questions

1. Which YOLO version and model size will be used?
2. What exact inputs and tasks will Random Forest and SVM handle?
3. Where will local footage come from, and how will permission be obtained?
4. What numeric success targets will be set for each metric?
