"""Fast classical CV pupil tracker supporting both 2P bright-pupil and IR dark-pupil modes."""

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
    auto_threshold: bool = True
    manual_threshold: int = 55  # used when auto_threshold=False
    threshold_offset: float = 18.0  # offset above iris (bright) or below iris (dark) in auto mode
    blur_ksize: int = 5  # odd Gaussian kernel size (0 or 1 disables)
    morph_ksize: int = 3  # morphological open/close kernel size
    glint_threshold: int = 185  # intensity above which small peaks are treated as specular glint
    glint_dilate_px: int = 4  # halo dilation radius around glint core before ring-median fill
    suppress_glint: bool = True
    min_area_px: float = 65.0
    max_area_px: float = 6000.0
    min_circularity: float = 0.45
    min_aspect_ratio: float = 0.55
    exclude_border_touching: bool = True
    use_convex_hull: bool = True
    return_debug_mask: bool = False


class ClassicalPupilTracker(PupilTracker):
    """Sub-millisecond classical CV pupil detector + ellipse fitter.

    In 2P bright-pupil mode, the pupil appears as a bright circular island surrounded
    by a dark iris ring inside the eye ROI. Excluding border-touching blobs removes
    bright fur/eyelid regions at the edges of the ROI, while glint suppression prevents
    specular corneal reflections from distorting the fitted ellipse.
    """

    def __init__(self, config: Optional[ClassicalTrackerConfig] = None) -> None:
        self.config = config or ClassicalTrackerConfig()
        self._last_center_roi: Optional[tuple[float, float]] = None

    def reset(self) -> None:
        self._last_center_roi = None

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
        if rh < 10 or rw < 10:
            return PupilMeasurement(
                frame_index=frame.index,
                timestamp_s=frame.timestamp_s,
                valid=False,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
                reason="roi_too_small",
            )

        work = crop.copy()

        # 1. Fast ring-median specular glint suppression (~0.1 ms vs ~1.8 ms for Telea inpaint)
        if cfg.suppress_glint:
            work = self._suppress_glint(work)

        # 2. Mild denoising
        k = cfg.blur_ksize
        if k >= 3:
            if k % 2 == 0:
                k += 1
            blurred = cv2.GaussianBlur(work, (k, k), 0)
        else:
            blurred = work

        # 3. Thresholding
        mask = self._segment(blurred)

        # 4. Morphological cleanup
        mk = cfg.morph_ksize
        if mk >= 3:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 5. Candidate contour scoring (RETR_TREE so we can keep foreground islands inside
        # a dark iris hole while skipping the dark iris hole contours themselves)
        best = self._find_best_candidate(mask, rw, rh)

        # 6. Dilated-pupil fallback: when a maximally dilated bright pupil bridges to bright fur
        # at the ROI border, step the threshold up or erode narrow bridges to separate it.
        if best is None and cfg.mode == "bright" and cfg.auto_threshold:
            base_t = self._compute_threshold(blurred)
            for delta in (12, 24):
                _, m_try = cv2.threshold(blurred, min(250, base_t + delta), 255, cv2.THRESH_BINARY)
                if mk >= 3:
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
                    m_try = cv2.morphologyEx(m_try, cv2.MORPH_OPEN, kernel)
                    m_try = cv2.morphologyEx(m_try, cv2.MORPH_CLOSE, kernel)
                best = self._find_best_candidate(m_try, rw, rh)
                if best is not None:
                    mask = m_try
                    break

            if best is None:
                # Snap thin fur-to-pupil bridges with a 7x7 opening + upper intensity cap
                k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                m_band = ((blurred >= min(250, base_t + 10)) & (blurred <= 155)).astype(np.uint8) * 255
                m_band = cv2.morphologyEx(m_band, cv2.MORPH_OPEN, k_open)
                best = self._find_best_candidate(m_band, rw, rh)
                if best is not None:
                    mask = m_band

        proc_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:
            return PupilMeasurement(
                frame_index=frame.index,
                timestamp_s=frame.timestamp_s,
                valid=False,
                processing_ms=proc_ms,
                reason="no_valid_candidate",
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
            debug_mask=mask if cfg.return_debug_mask else None,
        )

    def _find_best_candidate(
        self, mask: np.ndarray, rw: int, rh: int
    ) -> Optional[tuple[float, float, float, float, float, float, float]]:
        cfg = self.config
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        ref_cx, ref_cy = (
            self._last_center_roi if self._last_center_roi is not None else (rw * 0.5, rh * 0.5)
        )
        max_dist = math.hypot(rw, rh)

        best_score = -1.0
        best_result = None

        hier = hierarchy[0] if hierarchy is not None else None
        for idx, cnt in enumerate(contours):
            if hier is not None:
                # Even hierarchy depth = foreground (255) blob; odd depth = background (0) hole
                depth = 0
                parent = int(hier[idx][3])
                while parent != -1:
                    depth += 1
                    parent = int(hier[parent][3])
                if depth % 2 == 1:
                    continue
            if len(cnt) < 5:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if cfg.exclude_border_touching:
                if x <= 1 or y <= 1 or (x + bw) >= (rw - 1) or (y + bh) >= (rh - 1):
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

            # Ensure this contour encloses foreground (pupil) rather than a background hole (iris)
            icx, icy = int(round(ecx)), int(round(ecy))
            if not (0 <= icx < rw and 0 <= icy < rh and mask[icy, icx] > 0):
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
            dist_norm = math.hypot(ecx - ref_cx, ecy - ref_cy) / max(max_dist, 1.0)
            proximity = max(0.0, 1.0 - 2.0 * dist_norm)

            confidence = float(
                np.clip(0.45 * min(circularity, 1.0) + 0.35 * fill_ratio + 0.20 * aspect, 0.0, 1.0)
            )
            score = confidence * (0.6 + 0.4 * proximity)

            if score > best_score:
                best_score = score
                best_result = (ecx, ecy, major, minor, angle, ellipse_area, confidence)

        return best_result

    def _suppress_glint(self, work: np.ndarray) -> np.ndarray:
        """Replace small specular glints (and their bright halos) with surrounding ring median."""
        cfg = self.config
        rh, rw = work.shape[:2]
        # Only inspect the central eyeball region to avoid wasting time on bright fur specks
        my0, my1 = int(rh * 0.18), int(rh * 0.82)
        mx0, mx1 = int(rw * 0.18), int(rw * 0.82)
        sub_roi = work[my0:my1, mx0:mx1]
        glint_mask = (sub_roi >= cfg.glint_threshold).astype(np.uint8)
        if not np.any(glint_mask):
            return work

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(glint_mask)
        max_glint_area = max(20, int(0.025 * rw * rh))
        d = max(1, cfg.glint_dilate_px)
        k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (d + 3) + 1, 2 * (d + 3) + 1))

        sh, sw = sub_roi.shape
        for lbl in range(1, n_labels):
            area = stats[lbl, cv2.CC_STAT_AREA]
            if area > max_glint_area:
                continue
            x = stats[lbl, cv2.CC_STAT_LEFT]
            y = stats[lbl, cv2.CC_STAT_TOP]
            bw = stats[lbl, cv2.CC_STAT_WIDTH]
            bh = stats[lbl, cv2.CC_STAT_HEIGHT]
            if x <= 0 or y <= 0 or (x + bw) >= sw or (y + bh) >= sh:
                continue

            # Map back into full ROI coordinates with padding for the surrounding ring
            gx, gy = mx0 + x, my0 + y
            pad = d + 4
            x0, y0 = max(0, gx - pad), max(0, gy - pad)
            x1, y1 = min(rw, gx + bw + pad), min(rh, gy + bh + pad)
            sub_lbl = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            sub_lbl[gy - y0 : gy - y0 + bh, gx - x0 : gx - x0 + bw] = (
                labels[y : y + bh, x : x + bw] == lbl
            ).astype(np.uint8)
            inner = cv2.dilate(sub_lbl, k_inner)
            outer = cv2.dilate(sub_lbl, k_outer)
            ring = (outer > 0) & (inner == 0)
            sub_img = work[y0:y1, x0:x1]
            if np.any(ring):
                fill_val = int(np.median(sub_img[ring]))
                sub_img[inner > 0] = fill_val
        return work

    def _compute_threshold(self, blurred: np.ndarray) -> int:
        cfg = self.config
        if not cfg.auto_threshold:
            return cfg.manual_threshold
        h, w = blurred.shape
        cy0, cy1 = int(h * 0.12), int(h * 0.88)
        cx0, cx1 = int(w * 0.12), int(w * 0.88)
        center_patch = blurred[cy0:cy1, cx0:cx1]
        if cfg.mode == "bright":
            iris_level = float(np.percentile(center_patch, 3))
            return int(np.clip(iris_level + cfg.threshold_offset, 5, 250))
        iris_level = float(np.percentile(center_patch, 50))
        return int(np.clip(iris_level - cfg.threshold_offset, 5, 250))

    def _segment(self, blurred: np.ndarray) -> np.ndarray:
        thresh_val = self._compute_threshold(blurred)
        thresh_type = cv2.THRESH_BINARY if self.config.mode == "bright" else cv2.THRESH_BINARY_INV
        _, mask = cv2.threshold(blurred, thresh_val, 255, thresh_type)
        return mask
