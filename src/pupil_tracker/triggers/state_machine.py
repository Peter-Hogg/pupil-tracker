"""Closed-loop trigger state machine with blink gating, smoothing, hysteresis, and refractory logic."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Literal, Optional

import numpy as np

from pupil_tracker.types import PupilMeasurement, TriggerStatus

TriggerMetric = Literal["radius_px", "area_px", "pct_baseline"]
TriggerDirection = Literal["above", "below"]


@dataclass
class TriggerConfig:
    """Parameters governing closed-loop pupil triggering.

    When `metric == "radius_px"`, `threshold_on` and `threshold_off` are entered in
    equivalent pupil radius (px), and comparisons are performed directly in area space
    against precomputed `pi * r^2` (no per-frame sqrt).
    """

    enabled: bool = True
    metric: TriggerMetric = "radius_px"
    direction: TriggerDirection = "above"  # "above" (dilation) or "below" (constriction)
    threshold_on: float = 11.0  # radius (px), area (px^2), or % baseline depending on `metric`
    threshold_off: float = 9.5  # hysteresis reset value in the same units as `threshold_on`
    dwell_frames: int = 3  # consecutive frames past threshold_on before firing
    refractory_s: float = 1.0  # minimum time between triggers
    min_confidence: float = 0.55  # reject low-confidence fits as blinks/dropouts
    median_window: int = 3  # causal median filter length (odd >= 1)
    ema_alpha: float = 0.35  # causal EMA smoothing factor (1.0 = no EMA)
    baseline_window: int = 300  # rolling baseline window in valid frames
    max_relative_jump: float = 0.65  # reject single-frame area jumps larger than this fraction

    @property
    def effective_threshold_on(self) -> float:
        """Threshold in the plotted/compared metric space (area_px for radius_px & area_px)."""
        if self.metric == "radius_px":
            return math.pi * self.threshold_on * self.threshold_on
        return self.threshold_on

    @property
    def effective_threshold_off(self) -> float:
        """Hysteresis reset threshold in the plotted/compared metric space."""
        if self.metric == "radius_px":
            return math.pi * self.threshold_off * self.threshold_off
        return self.threshold_off


class TriggerStateMachine:
    """Converts per-frame PupilMeasurements into clean, blink-safe TriggerStatus events."""

    def __init__(self, config: Optional[TriggerConfig] = None) -> None:
        self.config = config or TriggerConfig()
        self._med_buf: deque[float] = deque(maxlen=max(1, self.config.median_window))
        self._baseline_buf: deque[float] = deque(maxlen=max(10, self.config.baseline_window))
        self._smoothed: float = np.nan
        self._last_valid_raw: float = np.nan
        self._consecutive_rejects: int = 0
        self._dwell_count: int = 0
        self._state_high: bool = False
        self._last_fire_ts: float = -1e9

    def reset(self) -> None:
        self._med_buf = deque(maxlen=max(1, self.config.median_window))
        self._baseline_buf = deque(maxlen=max(10, self.config.baseline_window))
        self._smoothed = np.nan
        self._last_valid_raw = np.nan
        self._consecutive_rejects = 0
        self._dwell_count = 0
        self._state_high = False
        self._last_fire_ts = -1e9

    def update(self, m: PupilMeasurement) -> TriggerStatus:
        cfg = self.config
        if self._med_buf.maxlen != max(1, cfg.median_window):
            self._med_buf = deque(self._med_buf, maxlen=max(1, cfg.median_window))
        if self._baseline_buf.maxlen != max(10, cfg.baseline_window):
            self._baseline_buf = deque(self._baseline_buf, maxlen=max(10, cfg.baseline_window))

        raw = m.area_px if m.valid else np.nan
        is_blink = (not m.valid) or (m.confidence < cfg.min_confidence) or (not np.isfinite(raw))

        # Reject single-frame impossible area jumps (unless we've been blind for >5 frames)
        if not is_blink and np.isfinite(self._last_valid_raw) and self._consecutive_rejects < 5:
            rel_jump = abs(raw - self._last_valid_raw) / max(self._last_valid_raw, 1.0)
            if rel_jump > cfg.max_relative_jump:
                is_blink = True

        if is_blink:
            self._consecutive_rejects += 1
            self._dwell_count = 0
            baseline = float(np.median(self._baseline_buf)) if self._baseline_buf else np.nan
            metric_val = self._compute_metric(self._smoothed, baseline)
            return TriggerStatus(
                frame_index=m.frame_index,
                timestamp_s=m.timestamp_s,
                raw_area_px=raw,
                smoothed_area_px=self._smoothed,
                baseline_area_px=baseline,
                metric_value=metric_val,
                is_blink=True,
                state_high=self._state_high,
                fired=False,
            )

        self._consecutive_rejects = 0
        self._last_valid_raw = raw
        self._med_buf.append(raw)
        med = float(np.median(self._med_buf))

        if not np.isfinite(self._smoothed):
            self._smoothed = med
        else:
            alpha = float(np.clip(cfg.ema_alpha, 0.01, 1.0))
            self._smoothed = alpha * med + (1.0 - alpha) * self._smoothed

        self._baseline_buf.append(self._smoothed)
        baseline = float(np.median(self._baseline_buf))
        metric_val = self._compute_metric(self._smoothed, baseline)

        fired = False
        if cfg.enabled and np.isfinite(metric_val):
            eff_on = cfg.effective_threshold_on
            eff_off = cfg.effective_threshold_off
            past_on = metric_val >= eff_on if cfg.direction == "above" else metric_val <= eff_on
            past_off = metric_val <= eff_off if cfg.direction == "above" else metric_val >= eff_off

            if not self._state_high:
                if past_on:
                    self._dwell_count += 1
                    refractory_ok = (m.timestamp_s - self._last_fire_ts) >= cfg.refractory_s
                    if self._dwell_count >= max(1, cfg.dwell_frames) and refractory_ok:
                        self._state_high = True
                        self._last_fire_ts = m.timestamp_s
                        self._dwell_count = 0
                        fired = True
                else:
                    self._dwell_count = 0
            else:
                if past_off:
                    self._state_high = False
                    self._dwell_count = 0

        return TriggerStatus(
            frame_index=m.frame_index,
            timestamp_s=m.timestamp_s,
            raw_area_px=raw,
            smoothed_area_px=self._smoothed,
            baseline_area_px=baseline,
            metric_value=metric_val,
            is_blink=False,
            state_high=self._state_high,
            fired=fired,
        )

    def _compute_metric(self, smoothed: float, baseline: float) -> float:
        if not np.isfinite(smoothed):
            return np.nan
        if self.config.metric == "pct_baseline":
            if not np.isfinite(baseline) or baseline <= 0:
                return np.nan
            return 100.0 * (smoothed / baseline)
        return smoothed
