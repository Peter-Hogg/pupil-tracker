"""Fast 2-stage classical CV pupil tracker:
Stage 1: Track & mask the circular eyeball (dark-disc vs. bright-surround matched filter).
Stage 2: Suppress specular corneal glint and segment/fit the pupil strictly inside the eyeball mask.

No neural networks — pure OpenCV/NumPy, ~1.4 ms/frame on CPU.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal, Optional

import cv2
import numpy as np

from pupil_tracker.types import Frame, PupilMeasurement, ROI
from .base import PupilTracker

PupilMode = Literal["bright", "dark"]


@dataclass
class ClassicalTrackerConfig:
    """Tunable parameters for ClassicalPupilTracker."""

    mode: PupilMode = "bright"  # "bright" for 2P retroreflection, "dark" for standard IR
    use_eyeball_mask: bool = True  # Stage 1: track eyeball circle and mask out surrounding fur
    eyeball_radius_fracs: tuple[float, ...] = (0.25, 0.28, 0.32, 0.38)  # radii as fraction of min(roi_w, roi_h)
    eyeball_mask_shrink: float = 0.82  # shrink detected eyeball radius to stay cleanly inside eyelid rim
    eyeball_glare_clip: float = 130.0  # clip bright fur glare before eyeball matched filtering
    eyeball_smooth_alpha: float = 0.35  # temporal EMA smoothing on eyeball circle (1.0 = no smoothing)
    auto_threshold: bool = True
    manual_threshold: int = 55  # used when auto_threshold=False
    threshold_offset: float = 14.0  # minimum contrast floor above iris (bright) or below iris (dark)
    blur_ksize: int = 5  # odd Gaussian kernel size (0 or 1 disables)
    morph_ksize: int = 5  # morphological open/close kernel size to suppress stray specks
    glint_threshold: int = 190  # intensity above which small spots inside eyeball are treated as glint
    glint_dilate_px: int = 4  # halo dilation radius around glint core before ring-median fill
    suppress_glint: bool = True
    min_area_px: float = 45.0
    max_area_px: float = 6000.0
    min_circularity: float = 0.45
    min_aspect_ratio: float = 0.55
    use_convex_hull: bool = True
    return_debug_mask: bool = False


class ClassicalPupilTracker(PupilTracker):
    """2-stage classical eyeball-masking + pupil ellipse tracker.

    Stage 1 detects the circular eyeball via a multi-radius dark-disc matched filter
    (bright eyelid/fur ring minus dark eyeball interior) on a 2x-downsampled crop.
    Masking out everything outside the eyeball eliminates surrounding fur glare, allowing
    Otsu thresholding inside the eyeball to cleanly track both tiny constricted pupils
    and maximally dilated 2P pupils without neural networks.
    """

    def __init__(self, config: Optional[ClassicalTrackerConfig] = None) -> None:
        self.config = config or ClassicalTrackerConfig()
        self._last_center_roi: Optional[tuple[float, float]] = None
        self._last_eye_roi: Optional[tuple[float, float, float]] = None
        self._kernel_cache_key: Optional[tuple[int, tuple[float, ...]]] = None
        self._kernels: list[tuple[float, np.ndarray]] = []

    def reset(self) -> None:
        self._last_center_roi = None
        self._last_eye_roi = None

    def _get_eyeball_kernels(self, roi_min_dim: int) -> list[tuple[float, np.ndarray]]:
        key = (roi_min_dim, self.config.eyeball_radius_fracs)
        if self._kernel_cache_key == key:
            return self._kernels
        kernels: list[tuple[float, np.ndarray]] = []
        # 4x downsampled matched-filter kernels (~0.15 ms total on CPU)
        scale = 0.25
        for frac in self.config.eyeball_radius_fracs:
            r_full = max(8.0, roi_min_dim * frac)
            r = max(2.0, r_full * scale)
            r_out = r + 2.5
            k_rad = int(math.ceil(r_out))
            yy, xx = np.ogrid[-k_rad : k_rad + 1, -k_rad : k_rad + 1]
            dist2 = xx * xx + yy * yy
            disc = dist2 <= r * r
            ring = (dist2 > (r + 0.5) ** 2) & (dist2 <= r_out * r_out)
            kernel = np.zeros_like(dist2, dtype=np.float32)
            if np.any(ring):
                kernel[ring] = 1.0 / float(ring.sum())
            if np.any(disc):
                kernel[disc] = -1.0 / float(disc.sum())
            kernels.append((r_full, kernel))
        self._kernel_cache_key = key
        self._kernels = kernels
        return kernels

    def _find_eyeball(self, crop: np.ndarray) -> tuple[float, float, float]:
        """Locate the circular eyeball (ex, ey, radius) in ROI coordinates at 4x downsampling."""
        rh, rw = crop.shape[:2]
        small = cv2.resize(crop, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        small = np.clip(small, 0.0, self.config.eyeball_glare_clip)
        sh, sw = small.shape
        margin = max(2, int(min(sh, sw) * 0.18))

        best_score = -1e9
        best_eye = (rw * 0.5, rh * 0.5, min(rw, rh) * 0.28)
        for r_full, kernel in self._get_eyeball_kernels(min(rw, rh)):
            resp = cv2.filter2D(small, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
            sub = resp[margin : sh - margin, margin : sw - margin]
            if sub.size == 0:
                continue
            _, max_val, _, max_loc = cv2.minMaxLoc(sub)
            if max_val > best_score:
                best_score = max_val
                best_eye = (
                    float((max_loc[0] + margin + 0.5) * 4.0),
                    float((max_loc[1] + margin + 0.5) * 4.0),
                    float(r_full),
                )

        if self._last_eye_roi is not None and self.config.eyeball_smooth_alpha < 1.0:
            a = float(np.clip(self.config.eyeball_smooth_alpha, 0.05, 1.0))
            lx, ly, lr = self._last_eye_roi
            # Reset smoothing if ROI jumped dramatically
            if math.hypot(best_eye[0] - lx, best_eye[1] - ly) < min(rw, rh) * 0.25:
                best_eye = (
                    a * best_eye[0] + (1.0 - a) * lx,
                    a * best_eye[1] + (1.0 - a) * ly,
                    a * best_eye[2] + (1.0 - a) * lr,
                )
        self._last_eye_roi = best_eye
        return best_eye

    def _suppress_glint(self, work: np.ndarray, eye_mask: np.ndarray) -> np.ndarray:
        """Replace specular corneal glints inside the eyeball mask with surrounding ring median."""
        cfg = self.config
        gmask = ((work >= cfg.glint_threshold) & (eye_mask > 0)).astype(np.uint8)
        if not np.any(gmask):
            return work
        d = max(1, cfg.glint_dilate_px)
        k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (d + 3) + 1, 2 * (d + 3) + 1))
        inner = cv2.dilate(gmask, k_inner)
        outer = cv2.dilate(gmask, k_outer)
        ring = (outer > 0) & (inner == 0) & (eye_mask > 0)
        if np.any(ring):
            work[inner > 0] = int(np.median(work[ring]))
        return work

    def _segment(self, blurred: np.ndarray, eye_mask: np.ndarray) -> np.ndarray:
        cfg = self.config
        eye_vals = blurred[eye_mask > 0]
        if eye_vals.size < 25:
            return np.zeros_like(blurred)

        if not cfg.auto_threshold:
            thresh_val = float(cfg.manual_threshold)
        else:
            if cfg.mode == "bright":
                otsu_t, _ = cv2.threshold(
                    eye_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                iris_floor = float(np.percentile(eye_vals, 10))
                pupil_hi = float(np.percentile(eye_vals, 98))
                # Slight upward bias above Otsu suppresses low-contrast rim specks and +1px halo
                midpoint = 0.5 * (iris_floor + pupil_hi)
                thresh_val = max(
                    float(otsu_t) + 0.15 * max(0.0, pupil_hi - float(otsu_t)),
                    0.5 * (float(otsu_t) + midpoint),
                    iris_floor + cfg.threshold_offset,
                )
            else:
                otsu_t, _ = cv2.threshold(
                    eye_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                )
                iris_ceil = float(np.percentile(eye_vals, 85))
                thresh_val = min(float(otsu_t), iris_ceil - cfg.threshold_offset)

        mask = np.zeros_like(blurred)
        if cfg.mode == "bright":
            mask[(blurred >= thresh_val) & (eye_mask > 0)] = 255
        else:
            mask[(blurred <= thresh_val) & (eye_mask > 0)] = 255
        return mask

    def track(self, frame: Frame, roi: Optional[ROI] = None) -> PupilMeasurement:
        t0 = time.perf_counter()
        cfg = self.config
        img = frame.image
        h_full, w_full = img.shape[:2]

        if roi is None:
            c_roi = ROI(0, 0, w_full, h_full)
            crop = img
        else:
            c_roi = roi.clamp(w_full, h_full)
            crop = img[c_roi.y : c_roi.y + c_roi.h, c_roi.x : c_roi.x + c_roi.w]

        rh, rw = crop.shape[:2]
        if rh < 16 or rw < 16:
            return PupilMeasurement(
                frame_index=frame.index,
                timestamp_s=frame.timestamp_s,
                valid=False,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
                reason="roi_too_small",
            )

        # Stage 1: Track eyeball circle and build strictly-inside-eyeball mask
        if cfg.use_eyeball_mask:
            ex, ey, er = self._find_eyeball(crop)
            eye_mask = np.zeros((rh, rw), dtype=np.uint8)
            mask_r = max(6, int(round(er * cfg.eyeball_mask_shrink)))
            cv2.circle(eye_mask, (int(round(ex)), int(round(ey))), mask_r, 255, -1)
        else:
            ex, ey, er = rw * 0.5, rh * 0.5, min(rw, rh) * 0.45
            eye_mask = np.full((rh, rw), 255, dtype=np.uint8)

        # Stage 2a: Fast vectorized glint suppression inside eyeball
        work = crop.copy()
        if cfg.suppress_glint:
            work = self._suppress_glint(work, eye_mask)

        # Stage 2b: Mild blur + Otsu thresholding strictly inside eyeball mask
        k = cfg.blur_ksize
        if k >= 3:
            blurred = cv2.GaussianBlur(work, (k | 1, k | 1), 0)
        else:
            blurred = work

        mask = self._segment(blurred, eye_mask)

        mk = cfg.morph_ksize
        if mk >= 3:
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk + 2, mk + 2))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        # Stage 2c: Score candidate contours & fit ellipse
        best = self._find_best_candidate(mask, ex, ey, er)
        proc_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:
            return PupilMeasurement(
                frame_index=frame.index,
                timestamp_s=frame.timestamp_s,
                valid=False,
                processing_ms=proc_ms,
                reason="no_valid_candidate",
                eye_x=float(c_roi.x + ex),
                eye_y=float(c_roi.y + ey),
                eye_radius=float(er),
                debug_mask=mask if cfg.return_debug_mask else None,
            )

        ecx, ecy, major, minor, angle, best_area, best_conf = best
        self._last_center_roi = (ecx, ecy)

        return PupilMeasurement(
            frame_index=frame.index,
            timestamp_s=frame.timestamp_s,
            valid=True,
            center_x=float(c_roi.x + ecx),
            center_y=float(c_roi.y + ecy),
            major_axis=float(major),
            minor_axis=float(minor),
            angle_deg=float(angle),
            area_px=float(best_area),
            confidence=best_conf,
            processing_ms=proc_ms,
            reason="ok",
            eye_x=float(c_roi.x + ex),
            eye_y=float(c_roi.y + ey),
            eye_radius=float(er),
            debug_mask=mask if cfg.return_debug_mask else None,
        )

    def _find_best_candidate(
        self,
        mask: np.ndarray,
        ex: float,
        ey: float,
        er: float,
    ) -> Optional[tuple[float, float, float, float, float, float, float]]:
        cfg = self.config
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None

        best_score = -1.0
        best_result = None
        max_dist = max(er, 1.0)

        for cnt in contours:
            if len(cnt) < 5:
                continue
            fit_pts = cv2.convexHull(cnt) if cfg.use_convex_hull else cnt
            if len(fit_pts) < 5:
                continue

            area = cv2.contourArea(fit_pts)
            if area < cfg.min_area_px or area > cfg.max_area_px:
                continue

            perim = cv2.arcLength(fit_pts, True)
            if perim <= 0:
                continue
            circularity = (4.0 * math.pi * area) / (perim * perim)
            if circularity < cfg.min_circularity:
                continue

            try:
                (ecx, ecy), (ax1, ax2), angle = cv2.fitEllipse(fit_pts)
            except cv2.error:
                continue

            major = max(ax1, ax2)
            minor = min(ax1, ax2)
            if major <= 1.0 or minor <= 1.0:
                continue
            aspect = minor / major
            if aspect < cfg.min_aspect_ratio:
                continue

            ellipse_area = math.pi * (major * 0.5) * (minor * 0.5)
            if ellipse_area < cfg.min_area_px or ellipse_area > cfg.max_area_px:
                continue

            fill_ratio = min(area, ellipse_area) / max(area, ellipse_area)
            dist_norm = math.hypot(ecx - ex, ecy - ey) / max_dist
            proximity = max(0.0, 1.0 - dist_norm)

            confidence = float(
                np.clip(0.45 * min(circularity, 1.0) + 0.35 * fill_ratio + 0.20 * aspect, 0.0, 1.0)
            )
            # Prefer larger well-formed blobs centered inside the eyeball (avoids tiny residual noise)
            area_weight = min(1.0, math.sqrt(ellipse_area) / max(er * 0.8, 1.0))
            score = confidence * (0.50 + 0.30 * proximity + 0.20 * area_weight)

            if score > best_score:
                best_score = score
                best_result = (ecx, ecy, major, minor, angle, ellipse_area, confidence)

        return best_result
