"""Aggregate plate reads for a tracked vehicle across video frames."""

from collections import defaultdict
from dataclasses import dataclass

from .pipeline import PlateRead
from .recognition import is_plausible


@dataclass(frozen=True)
class PlateVoteResult:
    text: str
    confidence: float
    uncertain: bool
    uncertainty_reasons: tuple[str, ...]
    crop: object
    detector_confidence: float
    frame_number: int | None
    timestamp_ms: float | None


class PlateVoter:
    """Combine OCR reads for one tracked vehicle."""

    def __init__(self, min_conf=0.60, min_votes=3):
        if min_votes < 1:
            raise ValueError("min_votes must be at least 1")
        if not 0.0 <= min_conf <= 1.0:
            raise ValueError("min_conf must be between 0 and 1")
        self.votes = defaultdict(lambda: defaultdict(list))
        self.reads = defaultdict(lambda: defaultdict(list))
        self.crops = defaultdict(dict)
        self.min_conf = min_conf
        self.min_votes = min_votes

    def add(self, track_id, read):
        if read is None:
            return
        self.votes[track_id][read.text].append(read.confidence)
        self.reads[track_id][read.text].append(read)
        previous = self.crops[track_id].get(read.text)
        if previous is None or read.confidence >= previous[0]:
            self.crops[track_id][read.text] = (read.confidence, read.crop)

    def result_details(self, track_id):
        """Return consensus text and metadata from its highest-confidence crop."""
        texts = self.votes.get(track_id)
        if not texts:
            return PlateVoteResult(
                "", 0.0, True, ("no_ocr_observation",), None, 0.0, None, None
            )
        text = max(texts, key=lambda value: (is_plausible(value), sum(texts[value])))
        confidences = texts[text]
        confidence = sum(confidences) / len(confidences)
        reasons = []
        if not text:
            reasons.append("unreadable")
        elif not is_plausible(text):
            reasons.append("implausible_format")
        if len(confidences) < self.min_votes:
            reasons.append("insufficient_votes")
        if confidence < self.min_conf:
            reasons.append("low_confidence")

        best_read = max(
            self.reads[track_id][text], key=lambda read: read.confidence
        )
        if "plate_crop_too_small" in best_read.uncertainty_reasons:
            reasons.append("plate_crop_too_small")
        return PlateVoteResult(
            text,
            confidence,
            bool(reasons),
            tuple(reasons),
            best_read.crop,
            best_read.detector_confidence,
            best_read.frame_number,
            best_read.timestamp_ms,
        )

    def result(self, track_id):
        """Return ``(text, mean confidence, uncertain)`` for compatibility."""
        result = self.result_details(track_id)
        return result.text, result.confidence, result.uncertain
