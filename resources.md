# Project Resources and Dataset Plan

This document maps dataset needs and useful resources to the seven ranked work areas in the project plan. Public datasets are starting points, not substitutes for footage and labels representative of Pakistani traffic.

## Dataset Catalog

| Dataset / Resource | Potential Use | Important Limitations |
|---|---|---|
| [BDD100K](https://bdd-data.berkeley.edu/) ([toolkit and label format](https://github.com/bdd100k/bdd100k)) | **Recommended starting dataset for the YOLO road-object baseline.** It provides annotated road objects, including cars, trucks, buses, motorcycles, riders, traffic lights, and traffic signs. | Its labels do not include the project's helmet/seat-belt violations, plate text, or configured stop-line events. BDD labels may need conversion to YOLO format. Road conditions and plates may not represent Pakistan. Check current access and dataset terms. |
| [UA-DETRAC](https://detrac-db.rit.albany.edu/) | Traffic-camera vehicle detection and tracking experiments | Vehicle-focused; does not provide the project's complete violation labels, helmet/seat-belt labels, or Pakistani plate data. Check current access and usage terms. |
| [Dark Zurich](https://www.trace.ethz.ch/publications/2019/GCMA/) | Supplementary urban nighttime imagery for low-light experiments | Not a substitute for labeled nighttime traffic videos from the target environment; verify dataset access and terms. |
| [LOL Low-Light](https://daooshee.github.io/BMVC2018website/) | Paired low-/normal-light images for experimenting with enhancement methods | Primarily useful for image-enhancement experiments; not a traffic detection or violation dataset. Verify terms before use. |
| [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) | Supplementary low-light object-detection research | Image-based and not a local traffic-violation dataset. Verify dataset terms and annotation suitability. |
| [CCPD](https://github.com/detectRecog/CCPD) | License-plate detection and recognition experiments | Plates are from a different region and format. The repository code license may not define the image dataset's terms; verify the dataset terms separately. |
| [UFPR-ALPR](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/) | End-to-end plate detection/recognition experiments | Brazilian plates differ from Pakistani plates. Check the dataset's access and research-use conditions. |

Dataset sites, downloads, and licenses can change. Before downloading or using any data, check the dataset's current terms, attribution requirements, permitted uses, and redistribution restrictions. Do not upload private or locally collected footage to a third-party service without permission.

## Resources by Work Distribution

### 1. Core Architecture, Repository Setup & Video I/O

**Dataset required:** No training dataset is required to build the architecture or video reader. Use a few short, permitted sample clips to verify file decoding, timestamps, frame resizing, and webcam input.

**Useful data:** A small subset of BDD100K or UA-DETRAC may be used for development if its current terms allow it. Add synthetic or generated clips for tests such as empty video, corrupt input, and known frame dimensions.

**Prepare:** Keep these smoke-test clips separate from training and evaluation data.

### 2. Dataset Curation, Local Footage & Annotation

**Dataset required:** This workstream creates the project's core dataset. Collect or obtain permitted local footage representative of Pakistani traffic, with daytime and nighttime conditions. Include varied camera angles and, where available, rain, blur, occlusion, and dense traffic.

**Supplementary sources:** BDD100K and UA-DETRAC can help bootstrap detection and tracking experiments. They do not replace local footage or annotations for the target violation types.

**Annotate as applicable:**

- vehicles and vehicle type
- motorcycle riders and helmets
- driver region and visible seat belt
- traffic lights and signal state
- license-plate bounding boxes and readable text, with uncertainty labels
- lane boundaries, stop lines, and allowed direction
- violation event type, timestamp, and vehicle track association

Keep footage provenance, consent/permission, source camera, date/condition, and applicable use restrictions with the dataset record.

### 3. Object Detection Setup & YOLO Baseline

**Dataset required:** Labeled frames for the classes configured in the YOLO detector, with a held-out test set containing day and night examples.

**Recommended annotated dataset:** Use **BDD100K** as the first fine-tuning dataset for a general road-object YOLO baseline. Its road-object annotations cover useful starting classes such as cars, trucks, buses, motorcycles, riders, and traffic lights. Download/access and label formats are documented through the [BDD100K toolkit](https://github.com/bdd100k/bdd100k) and [documentation](https://doc.bdd100k.com/). Convert its annotations to YOLO format if needed, and keep a documented class mapping.

**Important scope limit:** BDD100K does not provide the project's helmet/seat-belt labels, Pakistani plate recognition labels, or scene-specific red-light/lane/stop-line violation labels. Use those classes only after adding suitable annotations from permitted project footage. UA-DETRAC is an optional additional source for vehicle detection/tracking, but it is less suitable as the sole dataset for a broader road-object baseline.

**Baseline distinction:** If the initial goal is only to measure an off-the-shelf pretrained YOLO model, run it on a fixed, permitted local test sample without fine-tuning. For a dataset-trained baseline, fine-tune on BDD100K's annotated training split and evaluate on a held-out split; keep all frames from a source video in one split. In either case, report which classes are actually labeled and measured.

**Prepare:** Split by source video or camera before extracting frames so near-duplicate frames cannot leak between training, validation, and test sets. Record class mappings and report per-class precision, recall, F1, and mAP@0.5.

### 4. ByteTrack Integration & Spatial Rule Stubs

**Dataset required:** Sequential video with vehicle identities across frames for tracker checks, plus scene geometry for rule testing.

**Useful data:** UA-DETRAC is a candidate for traffic-camera vehicle tracking; BDD100K may supplement road-scene testing. Use permitted project footage for the actual stop-line, lane, and direction configuration.

**Annotate or configure:** vehicle boxes with frame timestamps and consistent track IDs; lane polygons; stop-line segments; allowed direction; and, for red-light testing, traffic-light location and signal state. Public vehicle-tracking data does not by itself label these rule events.

### 5. Nighttime Enhancement & RF/SVM Classifiers

**Night enhancement dataset required:** A set of nighttime traffic frames, preferably from the project's target environment, paired or otherwise consistently evaluated before and after enhancement. Record lighting conditions and retain the original frames.

**Supplementary data:** Dark Zurich and LOL can support early enhancement experiments. LOL is not traffic-specific, and neither should be used as the sole evidence that traffic detection improves. BDD100K may provide additional driving-scene night examples where available.

**RF/SVM dataset required:** Labeled examples for the exact classification task selected, such as helmet present/absent or visible seat belt/not visible. These can be crops and features derived from Workstream 2 annotations. Define labels and feature extraction before comparing classifiers.

**Evaluation rule:** First measure the unchanged YOLO baseline on a fixed nighttime test split. Then run the same model on enhanced versions of those same frames and compare detection metrics and FPS. Do not tune enhancement settings on the held-out test set.

### 6. Number Plate Cropping & OCR Pipeline

**Dataset required:** Plate crops with ground-truth text, including varied focus, motion blur, lighting, viewing angle, and occlusion. Include permitted Pakistani plates for meaningful target-region evaluation.

**Useful data:** CCPD and UFPR-ALPR are candidates for testing plate localization and OCR approaches, but their plate formats differ from Pakistan's. Use them as supplementary experiments, not as the only training or evaluation set.

**Annotate:** plate bounding box, exact readable text where possible, and an `uncertain` or `unreadable` status where the ground truth cannot be reliably determined. Restrict plate-text access and avoid exposing it in ordinary logs.

### 7. Evidence Logger, Evaluation & Literature Review

**Dataset required:** No separate dataset is needed for evidence logging. Evaluation requires a fixed, held-out set of labeled videos and frames drawn from the curated project dataset, including each condition being reported.

**Use:** Reuse the same test split for baseline and comparison runs; include ground truth for object detection, violation events, OCR, and tracking where the relevant metric is reported. Keep evaluation footage and labels separate from model tuning.

**Evidence metadata:** Link each candidate to its source, timestamp, track ID, rule/scene version, model versions, and evidence frame. Literature review is an ongoing activity and should record the source and methods behind selected datasets and metrics.

## Dataset Handling Checklist

- Confirm permission and applicable dataset terms before downloading, annotating, or sharing.
- Store source, license/terms reference, and collection permission alongside each dataset.
- Keep original footage immutable; derive resized, enhanced, and cropped data as separate outputs.
- Split data by video/camera/source before frame extraction to avoid leakage.
- Preserve day/night and other condition labels for stratified reporting.
- Document class definitions, annotation instructions, and uncertain-label policy.
- Limit access to faces, number plates, timestamps, and original evidence; blur faces where appropriate.
- Report dataset limitations and geographic/domain mismatch with every evaluation.
