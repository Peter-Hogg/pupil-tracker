"""Dynamic ROI motion tracker that keeps the eye window centered as the mouse moves."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from pupil_tracker.types import PupilMeasurement, ROI


@dataclass
class ROIFollowerConfig:
    """Parameters for damped deadband ROI motion correction."""

    enabled: bool = True
    deadband_px: float = 4.0  # ignore jitter smaller than this distance from ROI center
    alpha: float = 0.20  # exponential damping factor (0..1)
    max_step_px: float = 12.0  # maximum ROI shift per frame
    min_confidence: float = 0.55  # freeze ROI during blinks or low-confidence fits


class DynamicROIFollower:
    """Smoothly recenter the eye ROI around the tracked pupil while freezing on blinks."""

    def __init__(self, config: Optional[ROIFollowerConfig] = None) -> None:
        self.config = config or ROIFollowerConfig()
        self._fx: Optional[float] = None
        self._fy: Optional[float] = None

    def sync_manual(self, roi: Optional[ROI]) -> None:
        """Reset internal float position when the user manually moves the ROI."""
        if roi is None:
            self._fx = None
            self._fy = None
        else:
            self._fx = float(roi.x)
            self._fy = float(roi.y)

    def update(
        self,
        roi: Optional[ROI],
        measurement: PupilMeasurement,
        frame_w: int,
        frame_h: int,
    ) -> Optional[ROI]:
        cfg = self.config
        if roi is None or not cfg.enabled:
            return roi

        # Prefer tracking the eyeball center (stable across pupil dilations/saccades),
        # falling back to valid pupil center.
        has_eye = math.isfinite(measurement.eye_x) and math.isfinite(measurement.eye_y)
        if has_eye and (measurement.valid or measurement.confidence >= cfg.min_confidence):
            target_x, target_y = measurement.eye_x, measurement.eye_y
        elif measurement.valid and measurement.confidence >= cfg.min_confidence:
            target_x, target_y = measurement.center_x, measurement.center_y
        else:
            # Freeze ROI during blinks / dropouts
            return roi

        if self._fx is None or self._fy is None:
            self._fx = float(roi.x)
            self._fy = float(roi.y)

        roi_cx = self._fx + roi.w * 0.5
        roi_cy = self._fy + roi.h * 0.5
        dx = target_x - roi_cx
        dy = target_y - roi_cy
        dist = math.hypot(dx, dy)
        if dist <= cfg.deadband_px:
            return roi

        step_x = max(-cfg.max_step_px, min(cfg.max_step_px, cfg.alpha * dx))
        step_y = max(-cfg.max_step_px, min(cfg.max_step_px, cfg.alpha * dy))

        self._fx = max(0.0, min(float(frame_w - roi.w), self._fx + step_x))
        self._fy = max(0.0, min(float(frame_h - roi.h), self._fy + step_y))

        new_x = int(round(self._fx))
        new_y = int(round(self._fy))
        if new_x == roi.x and new_y == roi.y:
            return roi
        return ROI(x=new_x, y=new_y, w=roi.w, h=roi.h).clamp(frame_w, frame_h)
