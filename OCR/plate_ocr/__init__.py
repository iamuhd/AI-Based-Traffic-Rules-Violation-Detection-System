"""Modular number-plate detection and OCR pipeline."""

from .pipeline import PlatePipeline, PlateRead
from .voting import PlateVoter

__all__ = ["PlatePipeline", "PlateRead", "PlateVoter"]
