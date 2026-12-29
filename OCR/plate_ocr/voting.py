"""Aggregate plate reads for a tracked vehicle across video frames."""

from collections import defaultdict

from .recognition import is_plausible


class PlateVoter:
    """Combine OCR reads for one tracked vehicle."""

    def __init__(self, min_conf=0.60, min_votes=3):
        if min_votes < 1:
            raise ValueError("min_votes must be at least 1")
        self.votes = defaultdict(lambda: defaultdict(list))
        self.crops = defaultdict(dict)
        self.min_conf = min_conf
        self.min_votes = min_votes

    def add(self, track_id, read):
        if read is None:
            return
        self.votes[track_id][read.text].append(read.confidence)
        previous = self.crops[track_id].get(read.text)
        if previous is None or read.confidence >= previous[0]:
            self.crops[track_id][read.text] = (read.confidence, read.crop)

    def result(self, track_id):
        """Return ``(text, mean confidence, uncertain)`` for a vehicle track."""
        texts = self.votes.get(track_id)
        if not texts:
            return "", 0.0, True
        text = max(texts, key=lambda value: (is_plausible(value), sum(texts[value])))
        confidences = texts[text]
        confidence = sum(confidences) / len(confidences)
        uncertain = (
            len(confidences) < self.min_votes
            or confidence < self.min_conf
            or not is_plausible(text)
        )
        return text, confidence, uncertain
