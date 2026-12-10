"""Unit tests for classical pupil tracker and closed-loop trigger state machine."""

from __future__ import annotations

import math

import cv2
import numpy as np

from pupil_tracker.trackers import ClassicalPupilTracker, ClassicalTrackerConfig
from pupil_tracker.triggers import TriggerConfig, TriggerStateMachine
from pupil_tracker.types import Frame, PupilMeasurement, ROI


def _make_synthetic_eye(
    mode: str = "bright",
    radius: int = 16,
    add_glint: bool = True,
) -> np.ndarray:
    img = np.full((120, 120), 180, dtype=np.uint8)  # bright fur outside eyeball
    # Dark eyeball / iris
    cv2.circle(img, (60, 60), 42, 25 if mode == "bright" else 140, -1)
    # Pupil
    pupil_val = 120 if mode == "bright" else 20
    cv2.circle(img, (62, 58), radius, pupil_val, -1)
    # Specular corneal glint
    if add_glint:
        cv2.circle(img, (57, 54), 3, 255, -1)
    return img


def test_bright_pupil_with_glint():
    img = _make_synthetic_eye(mode="bright", radius=16, add_glint=True)
    tracker = ClassicalPupilTracker(ClassicalTrackerConfig(mode="bright"))
    m = tracker.track(Frame(index=0, timestamp_s=0.0, image=img), roi=ROI(10, 10, 100, 100))
    assert m.valid
    assert abs(m.center_x - 62.0) < 2.5
    assert abs(m.center_y - 58.0) < 2.5
    expected_area = math.pi * 16 * 16
    assert abs(m.area_px - expected_area) / expected_area < 0.20


def test_dark_pupil_with_glint():
    img = _make_synthetic_eye(mode="dark", radius=15, add_glint=True)
    tracker = ClassicalPupilTracker(ClassicalTrackerConfig(mode="dark"))
    m = tracker.track(Frame(index=0, timestamp_s=0.0, image=img), roi=ROI(10, 10, 100, 100))
    assert m.valid
    assert abs(m.center_x - 62.0) < 2.5
    assert abs(m.center_y - 58.0) < 2.5


def test_trigger_hysteresis_dwell_blink_and_refractory():
    sm = TriggerStateMachine(
        TriggerConfig(
            metric="area_px",
            direction="above",
            threshold_on=500.0,
            threshold_off=400.0,
            dwell_frames=2,
            refractory_s=1.0,
            median_window=1,
            ema_alpha=1.0,
        )
    )

    def step(i: int, ts: float, area: float, valid: bool = True):
        return sm.update(
            PupilMeasurement(
                frame_index=i,
                timestamp_s=ts,
                valid=valid,
                area_px=area,
                confidence=0.9 if valid else 0.0,
            )
        )

    assert not step(0, 0.0, 350.0).fired
    # Single frame above threshold -> dwell not yet met
    assert not step(1, 0.1, 520.0).fired
    # Blink resets dwell counter
    assert step(2, 0.2, float("nan"), valid=False).is_blink
    assert not step(3, 0.3, 520.0).fired
    # Second consecutive valid frame above threshold -> fires!
    assert step(4, 0.4, 530.0).fired
    # Stays high -> does not re-fire
    assert not step(5, 0.5, 550.0).fired
    # Drops below threshold_off -> resets state_high
    assert not step(6, 0.6, 380.0).state_high
    # Crosses threshold_on again within refractory period (1.0s from t=0.4) -> blocked
    assert not step(7, 0.8, 520.0).fired
    assert not step(8, 0.9, 530.0).fired
    # After refractory expires (t >= 1.4) -> fires again
    assert step(9, 1.5, 530.0).fired


def test_radius_trigger_uses_area_space():
    # r_on = 10 -> area_on = pi * 100 ~= 314.16; r_off = 8 -> area_off ~= 201.06
    sm = TriggerStateMachine(
        TriggerConfig(
            metric="radius_px",
            direction="above",
            threshold_on=10.0,
            threshold_off=8.0,
            dwell_frames=1,
            refractory_s=0.0,
            median_window=1,
            ema_alpha=1.0,
        )
    )
    m_low = PupilMeasurement(frame_index=0, timestamp_s=0.0, valid=True, area_px=280.0, confidence=0.9)
    m_high = PupilMeasurement(frame_index=1, timestamp_s=0.1, valid=True, area_px=340.0, confidence=0.9)
    assert not sm.update(m_low).fired
    assert sm.update(m_high).fired


def test_dynamic_roi_follower_tracks_motion_and_freezes_on_blink():
    from pupil_tracker.roi_tracker import DynamicROIFollower, ROIFollowerConfig

    follower = DynamicROIFollower(
        ROIFollowerConfig(enabled=True, deadband_px=3.0, alpha=0.5, max_step_px=10.0)
    )
    roi = ROI(50, 50, 100, 100)  # center at (100, 100)
    follower.sync_manual(roi)

    # Pupil shifts +16 px in x -> ROI should nudge right by alpha*16 = 8 px
    m_shift = PupilMeasurement(
        frame_index=0, timestamp_s=0.0, valid=True, center_x=116.0, center_y=100.0, confidence=0.9
    )
    roi2 = follower.update(roi, m_shift, frame_w=400, frame_h=300)
    assert roi2 is not None and roi2.x == 58 and roi2.y == 50

    # Blink frame -> ROI must stay frozen
    m_blink = PupilMeasurement(frame_index=1, timestamp_s=0.1, valid=False, confidence=0.0)
    roi3 = follower.update(roi2, m_blink, frame_w=400, frame_h=300)
    assert roi3 == roi2
