"""Abstract base class for camera and replay frame sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from pupil_tracker.types import Frame


class FrameSource(ABC):
    """Interface implemented by all live camera and offline replay sources."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the camera or dataset."""

    @abstractmethod
    def read(self) -> Optional[Frame]:
        """Return the next grayscale uint8 Frame, or None if stream ended."""

    @abstractmethod
    def close(self) -> None:
        """Release camera / file resources."""

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
