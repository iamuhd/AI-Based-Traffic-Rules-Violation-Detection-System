"""Plate crop and image preprocessing helpers."""


def crop_box(image, box, pad=0.0):
    """Crop ``(x1, y1, x2, y2)`` with fractional padding, clipped to image bounds."""
    if pad < 0:
        raise ValueError("pad must be non-negative")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * pad, (y2 - y1) * pad
    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(width, int(x2 + pad_x))
    y2 = min(height, int(y2 + pad_y))
    return image[y1:y2, x1:x2].copy()


def preprocess(crop):
    """Return grayscale, contrast-enhanced, and thresholded OCR variants."""
    import cv2

    if crop is None or crop.size == 0:
        raise ValueError("Cannot preprocess an empty plate crop")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = max(1.0, 320 / gray.shape[1])
    gray = cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    smooth = cv2.bilateralFilter(clahe, 7, 50, 50)
    _, binary = cv2.threshold(
        smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return [gray, smooth, binary]
