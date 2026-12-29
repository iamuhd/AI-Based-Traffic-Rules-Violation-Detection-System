"""Shared configuration for the plate OCR demo."""

from pathlib import Path

DEFAULT_VEHICLE_MODEL = (
    Path(__file__).resolve().parents[2]
    / "YOLO_Baseline"
    / "bdd100k_full"
    / "best.pt"
)
VEHICLE_CLASSES = (2, 3, 4, 6)  # BDD100K: car, truck, bus, motor
ALLOWED_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
IGNORED_PLATE_WORDS = {
    "PUNJAB",
    "SINDH",
    "BALOCHISTAN",
    "ISLAMABAD",
    "ICT",
    "KPK",
    "PAKISTAN",
}
