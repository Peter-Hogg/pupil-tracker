"""Core data structures shared across capture, tracking, triggering, and GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass(slots=True)
class ROI:
    """Axis-aligned region of interest in full-frame pixel coordinates."""

    x: int
    y: int
    w: int
    h: int

    def clamp(self, frame_w: int, frame_h: int) -> ROI:
        x = max(0, min(self.x, frame_w - 2))
        y = max(0, min(self.y, frame_h - 2))
        w = max(2, min(self.w, frame_w - x))
        h = max(2, min(self.h, frame_h - y))
        return ROI(x=x, y=y, w=w, h=h)

    def crop(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        c = self.clamp(w, h)
        return image[c.y : c.y + c.h, c.x : c.x + c.w]


@dataclass(slots=True)
class Frame:
    """A single acquired camera or replay frame."""

    index: int
    timestamp_s: float
    image: np.ndarray  # 2D uint8 grayscale
    source_name: str = ""


@dataclass(slots=True)
class PupilMeasurement:
    """Tracked pupil geometry in full-frame pixel coordinates."""

    frame_index: int
    timestamp_s: float
    valid: bool
    center_x: float = np.nan
    center_y: float = np.nan
    major_axis: float = np.nan  # full major diameter (px)
    minor_axis: float = np.nan  # full minor diameter (px)
    angle_deg: float = np.nan
    area_px: float = np.nan
    confidence: float = 0.0
    processing_ms: float = 0.0
    reason: str = ""
    # Optional tracked eyeball ellipse in full-frame pixel coordinates
    eye_x: float = np.nan
    eye_y: float = np.nan
    eye_radius: float = np.nan
    eye_aspect: float = 1.0  # ry / rx (1.0 = circle, <1.0 = horizontally elongated ellipse)
    # Optional debug mask in ROI coordinates (not logged to CSV)
    debug_mask: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass(slots=True)
class TriggerStatus:
    """Output of the closed-loop trigger state machine for one frame."""

    frame_index: int
    timestamp_s: float
    raw_area_px: float
    smoothed_area_px: float
    baseline_area_px: float
    metric_value: float  # value compared against threshold (area_px or relative %)
    is_blink: bool
    state_high: bool
    fired: bool
