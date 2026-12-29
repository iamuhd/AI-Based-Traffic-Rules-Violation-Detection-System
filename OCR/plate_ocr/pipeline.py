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


class PlatePipeline:
    def __init__(self, plate_model, min_conf=0.60, det_conf=0.35, gpu=True):
        from ultralytics import YOLO
        import easyocr

        self.detector = YOLO(plate_model)
        self.reader = easyocr.Reader(["en"], gpu=gpu)
        self.min_conf = min_conf
        self.det_conf = det_conf

    def detect_plate(self, vehicle_image):
        """Return the most confident plate crop inside a vehicle image, or None."""
        boxes = self.detector(
            vehicle_image, conf=self.det_conf, verbose=False
        )[0].boxes
        if len(boxes) == 0:
            return None

        best = int(boxes.conf.argmax())
        crop = crop_box(vehicle_image, boxes.xyxy[best].tolist(), pad=0.05)
        if crop.shape[0] < 12 or crop.shape[1] < 30:
            return None
        return crop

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

    def read_plate(self, frame, vehicle_box):
        """Return a plate read for one vehicle box, or None when no plate is found."""
        vehicle = crop_box(frame, vehicle_box)
        if vehicle.size == 0:
            return None
        plate = self.detect_plate(vehicle)
        if plate is None:
            return None
        text, confidence = self.ocr(plate)
        uncertain = confidence < self.min_conf or not is_plausible(text)
        return PlateRead(text, confidence, uncertain, plate)
