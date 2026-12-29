"""Modular number-plate detection and OCR pipeline."""

from .pipeline import PlatePipeline, PlateRead
from .voting import PlateVoteResult, PlateVoter

__all__ = ["PlatePipeline", "PlateRead", "PlateVoteResult", "PlateVoter"]
