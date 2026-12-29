"""Plate detector and OCR engine integration."""

from dataclasses import dataclass

from .config import ALLOWED_CHARACTERS
from .image import crop_box, preprocess
from .recognition import clean_text, is_plausible


@dataclass
class PlateRead:
    text: str
    confidence: float
    uncertain: bool
    crop: object
    detector_confidence: float = 0.0
    frame_number: int | None = None
    timestamp_ms: float | None = None
    uncertainty_reasons: tuple[str, ...] = ()


class PlatePipeline:
    def __init__(self, plate_model, min_conf=0.60, det_conf=0.35, gpu=True):
        if not 0.0 <= min_conf <= 1.0 or not 0.0 <= det_conf <= 1.0:
            raise ValueError("min_conf and det_conf must be between 0 and 1")
        from ultralytics import YOLO
        import easyocr

        self.detector = YOLO(plate_model)
        self.reader = easyocr.Reader(["en"], gpu=gpu)
        self.min_conf = min_conf
        self.det_conf = det_conf

    def locate_plate(self, vehicle_image):
        """Return the most confident plate crop and detector confidence, or None."""
        boxes = self.detector(
            vehicle_image, conf=self.det_conf, verbose=False
        )[0].boxes
        if len(boxes) == 0:
            return None

        best = int(boxes.conf.argmax())
        crop = crop_box(vehicle_image, boxes.xyxy[best].tolist(), pad=0.05)
        return crop, float(boxes.conf[best])

    def detect_plate(self, vehicle_image):
        """Return the most confident plate crop inside a vehicle image, or None."""
        located = self.locate_plate(vehicle_image)
        if located is None:
            return None
        return located[0]

    def ocr(self, crop):
        best_text, best_confidence = "", 0.0
        for variant in preprocess(crop):
            text, confidence = clean_text(
                self.reader.readtext(variant, allowlist=ALLOWED_CHARACTERS)
            )
            if (is_plausible(text), confidence) > (
                is_plausible(best_text),
                best_confidence,
            ):
                best_text, best_confidence = text, confidence
        return best_text, best_confidence

    def read_plate(self, frame, vehicle_box, frame_number=None, timestamp_ms=None):
        """Return a plate read for one vehicle box, or None when no plate is found."""
        vehicle = crop_box(frame, vehicle_box)
        if vehicle.size == 0:
            return None
        located = self.locate_plate(vehicle)
        if located is None:
            return None
        plate, detector_confidence = located
        if plate.shape[0] < 12 or plate.shape[1] < 30:
            return PlateRead(
                "",
                0.0,
                True,
                plate,
                detector_confidence,
                frame_number,
                timestamp_ms,
                ("plate_crop_too_small",),
            )

        text, confidence = self.ocr(plate)
        reasons = []
        if not text:
            reasons.append("unreadable")
        elif not is_plausible(text):
            reasons.append("implausible_format")
        if confidence < self.min_conf:
            reasons.append("low_confidence")
        return PlateRead(
            text,
            confidence,
            bool(reasons),
            plate,
            detector_confidence,
            frame_number,
            timestamp_ms,
            tuple(reasons),
        )
