"""Abstract base class for pupil tracking algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from pupil_tracker.types import Frame, PupilMeasurement, ROI


class PupilTracker(ABC):
    """Interface for classical CV or deep-learning pupil trackers."""

    @abstractmethod
    def track(self, frame: Frame, roi: Optional[ROI] = None) -> PupilMeasurement:
        """Detect and fit the pupil in `frame` (optionally restricted to `roi`)."""

    def reset(self) -> None:
        """Reset any temporal tracking state."""
