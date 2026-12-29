"""OCR output normalization and plate plausibility checks."""

import re

from .config import IGNORED_PLATE_WORDS


def clean_text(results):
    """Join EasyOCR detections top-to-bottom, left-to-right, including two-line plates."""
    items = []
    for bbox, text, confidence in results:
        text = re.sub(r"[^A-Z0-9]", "", text.upper())
        if not text or text in IGNORED_PLATE_WORDS:
            continue
        xs, ys = [point[0] for point in bbox], [point[1] for point in bbox]
        items.append(
            (
                sum(ys) / len(ys),
                min(xs),
                max(ys) - min(ys),
                text,
                float(confidence),
            )
        )
    if not items:
        return "", 0.0

    items.sort(key=lambda item: item[0])
    rows = [[items[0]]]
    for item in items[1:]:
        if item[0] - rows[-1][-1][0] > 0.5 * item[2]:
            rows.append([item])
        else:
            rows[-1].append(item)

    ordered = [item for row in rows for item in sorted(row, key=lambda x: x[1])]
    joined = "".join(item[3] for item in ordered)
    confidence = sum(item[4] * len(item[3]) for item in ordered) / len(joined)
    return joined, confidence


def is_plausible(text):
    """Loose format check because Pakistani plate formats vary."""
    return 4 <= len(text) <= 10 and any(character.isdigit() for character in text)
