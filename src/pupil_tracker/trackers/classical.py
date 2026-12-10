"""Fast, low-jitter 2-stage classical CV pupil tracker:
Stage 1: Track & mask the circular eyeball (dark-disc vs. bright-surround matched filter).
Stage 2: Track persistent corneal glint + histogram-based Otsu segmentation & ellipse fit.

No neural networks — pure OpenCV/NumPy, ~0.4-0.6 ms/frame median on CPU with tight tail latency.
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
FitShape = Literal["circle", "ellipse"]


def _fit_circle(pts: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    """Closed-form Kasa least-squares circle fit.

    Returns (cx, cy, radius, normalized_residual) or None if degenerate.
    """
    xy = pts.reshape(-1, 2).astype(np.float64)
    if xy.shape[0] < 5:
        return None
    x = xy[:, 0]
    y = xy[:, 1]
    xm = x.mean()
    ym = y.mean()
    u = x - xm
    v = y - ym
    suu = float(np.dot(u, u))
    suv = float(np.dot(u, v))
    svv = float(np.dot(v, v))
    det = suu * svv - suv * suv
    if abs(det) < 1e-9:
        return None
    r2 = u * u + v * v
    suuu_svvu = 0.5 * float(np.dot(r2, u))
    svvv_suuv = 0.5 * float(np.dot(r2, v))
    uc = (suuu_svvu * svv - svvv_suuv * suv) / det
    vc = (suu * svvv_suuv - suv * suuu_svvu) / det
    r = math.sqrt(max(0.0, uc * uc + vc * vc + (suu + svv) / xy.shape[0]))
    if not math.isfinite(r) or r <= 1.0:
        return None
    cx = xm + uc
    cy = ym + vc
    dists = np.hypot(x - cx, y - cy)
    norm_res = float(np.mean(np.abs(dists - r)) / max(r, 1.0))
    return float(cx), float(cy), float(r), norm_res


def _otsu_and_percentiles_from_hist(hist: np.ndarray, total: int) -> tuple[float, float, float, float, float]:
    """Compute Otsu threshold, p05, p10, p75, and p98 directly from a 256-bin uint8 histogram (~0.02 ms)."""
    cdf = np.cumsum(hist)
    p05 = float(np.searchsorted(cdf, 0.05 * total))
    p10 = float(np.searchsorted(cdf, 0.10 * total))
    p75 = float(np.searchsorted(cdf, 0.75 * total))
    p98 = float(np.searchsorted(cdf, 0.98 * total))

    bins = np.arange(256, dtype=np.float64)
    w_bg = cdf.astype(np.float64)
    w_fg = float(total) - w_bg
    cum_mean = np.cumsum(hist * bins)
    total_mean = cum_mean[-1]

    valid = (w_bg > 0) & (w_fg > 0)
    if not np.any(valid):
        return 127.0, p05, p10, p75, p98

    mean_bg = np.zeros(256, dtype=np.float64)
    mean_fg = np.zeros(256, dtype=np.float64)
    mean_bg[valid] = cum_mean[valid] / w_bg[valid]
    mean_fg[valid] = (total_mean - cum_mean[valid]) / w_fg[valid]
    between_var = w_bg * w_fg * (mean_bg - mean_fg) ** 2
    otsu_t = float(np.argmax(between_var))
    return otsu_t, p05, p10, p75, p98


@dataclass
class ClassicalTrackerConfig:
    """Tunable parameters for ClassicalPupilTracker."""

    mode: PupilMode = "bright"  # "bright" for 2P retroreflection, "dark" for standard IR
    fit_shape: FitShape = "circle"  # "circle" (default, robust to eyelid clipping) or "ellipse"
    use_eyeball_mask: bool = True  # Stage 1: track eyeball circle/ellipse and mask out surrounding fur
    eyeball_radius_fracs: tuple[float, ...] = (0.25, 0.28, 0.32, 0.38)
    eyeball_aspect_ratio: float = 1.0  # ry / rx (1.0 = circular eye, ~0.65-0.80 = oblique almond eye)
    eyeball_mask_shrink: float = 0.82  # tight inside eyeball rim; small rim slivers rejected separately
    eyeball_glare_clip: float = 130.0  # clip bright fur glare before eyeball matched filtering
    eyeball_smooth_alpha: float = 0.45  # responsive EMA smoothing on eyeball circle
    eyeball_update_every: int = 2  # run fast 4x eyeball search every 2 frames (~1.0 ms median)
    auto_threshold: bool = True
    manual_threshold: int = 55  # used when auto_threshold=False
    threshold_offset: float = 14.0  # minimum contrast floor above iris (bright) or below iris (dark)
    blur_ksize: int = 5  # odd Gaussian kernel size (0 or 1 disables)
    morph_ksize: int = 5  # 5x5 opening suppresses glint/rim fragments cleanly
    glint_threshold: int = 190  # intensity above which small spots inside eyeball are treated as glint
    glint_dilate_px: int = 4  # halo dilation radius around glint core before ring-median fill
    glint_persistence_frames: int = 15  # keep suppressing persistent glint location for N frames if it dims
    suppress_glint: bool = True
    min_area_px: float = 40.0
    max_area_px: float = 25000.0  # scales to both wide-field and zoomed-in eye cameras
    small_rim_reject_area_px: float = 250.0  # reject small eyelid/tear-duct blobs touching eye_mask rim
    min_circularity: float = 0.45
    min_aspect_ratio: float = 0.55
    use_convex_hull: bool = True
    return_debug_mask: bool = False


class ClassicalPupilTracker(PupilTracker):
    """Low-jitter 2-stage classical eyeball-masking + persistent-glint + histogram-Otsu tracker."""

    def __init__(self, config: Optional[ClassicalTrackerConfig] = None) -> None:
        self.config = config or ClassicalTrackerConfig()
        self._last_center_roi: Optional[tuple[float, float]] = None
        self._last_eye_roi: Optional[tuple[float, float, float]] = None
        self._last_eye_shape: Optional[tuple[int, int]] = None
        self._eye_frame_counter: int = 0

        # Persistent corneal glint state in ROI coordinates: (gx, gy, radius, frames_since_seen)
        self._glint_pos: Optional[tuple[float, float, float]] = None
        self._glint_age: int = 999

        # Preallocated / cached kernels so the hot loop does minimal allocations
        self._kernel_cache_key: Optional[tuple[int, float, tuple[float, ...]]] = None
        self._kernels: list[tuple[float, np.ndarray]] = []
        self._morph_cache_k: int = -1
        self._k_open: Optional[np.ndarray] = None
        self._k_close: Optional[np.ndarray] = None
        self._glint_cache_d: int = -1
        self._k_g_inner: Optional[np.ndarray] = None
        self._k_g_outer: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._last_center_roi = None
        self._last_eye_roi = None
        self._last_eye_shape = None
        self._eye_frame_counter = 0
        self._glint_pos = None
        self._glint_age = 999

    def _get_morph_kernels(self, mk: int) -> tuple[np.ndarray, np.ndarray]:
        if self._morph_cache_k != mk or self._k_open is None or self._k_close is None:
            self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
            self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk + 2, mk + 2))
            self._morph_cache_k = mk
        return self._k_open, self._k_close

    def _get_glint_kernels(self, d: int) -> tuple[np.ndarray, np.ndarray]:
        if self._glint_cache_d != d or self._k_g_inner is None or self._k_g_outer is None:
            self._k_g_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
            self._k_g_outer = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * (d + 3) + 1, 2 * (d + 3) + 1)
            )
            self._glint_cache_d = d
        return self._k_g_inner, self._k_g_outer

    def _get_eyeball_kernels(self, roi_ref_dim: int) -> list[tuple[float, np.ndarray]]:
        aspect = float(np.clip(self.config.eyeball_aspect_ratio, 0.4, 1.5))
        key = (roi_ref_dim, round(aspect, 3), self.config.eyeball_radius_fracs)
        if self._kernel_cache_key == key:
            return self._kernels
        kernels: list[tuple[float, np.ndarray]] = []
        scale = 0.25  # 4x downsampled matched-filter kernels
        for frac in self.config.eyeball_radius_fracs:
            rx_full = max(8.0, roi_ref_dim * frac)
            rx = max(2.0, rx_full * scale)
            ry = max(2.0, rx * aspect)
            rx_out = rx + 2.5
            ry_out = ry + 2.5
            kx = int(math.ceil(rx_out))
            ky = int(math.ceil(ry_out))
            yy, xx = np.ogrid[-ky : ky + 1, -kx : kx + 1]
            norm_in = (xx / rx) ** 2 + (yy / ry) ** 2
            norm_pad = (xx / (rx + 0.5)) ** 2 + (yy / (ry + 0.5)) ** 2
            norm_out = (xx / rx_out) ** 2 + (yy / ry_out) ** 2
            disc = norm_in <= 1.0
            ring = (norm_pad > 1.0) & (norm_out <= 1.0)
            kernel = np.zeros_like(norm_in, dtype=np.float32)
            if np.any(ring):
                kernel[ring] = 1.0 / float(ring.sum())
            if np.any(disc):
                kernel[disc] = -1.0 / float(disc.sum())
            kernels.append((rx_full, kernel))
        self._kernel_cache_key = key
        self._kernels = kernels
        return kernels

    def _find_eyeball(self, crop: np.ndarray, force: bool = False) -> tuple[float, float, float]:
        """Locate the circular eyeball (ex, ey, radius) in ROI coordinates at 4x downsampling."""
        rh, rw = crop.shape[:2]
        every = max(1, self.config.eyeball_update_every)
        if (
            not force
            and self._last_eye_roi is not None
            and self._last_eye_shape == (rh, rw)
            and (self._eye_frame_counter % every) != 0
        ):
            self._eye_frame_counter += 1
            return self._last_eye_roi

        self._eye_frame_counter += 1
        self._last_eye_shape = (rh, rw)

        small = cv2.resize(crop, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        np.clip(small, 0.0, self.config.eyeball_glare_clip, out=small)
        sh, sw = small.shape
        margin = max(2, int(min(sh, sw) * 0.18))

        best_score = -1e9
        ref_dim = rw if self.config.eyeball_aspect_ratio < 0.95 else min(rw, rh)
        best_eye = (rw * 0.5, rh * 0.5, ref_dim * 0.28)
        for r_full, kernel in self._get_eyeball_kernels(ref_dim):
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
            if math.hypot(best_eye[0] - lx, best_eye[1] - ly) < min(rw, rh) * 0.25:
                best_eye = (
                    a * best_eye[0] + (1.0 - a) * lx,
                    a * best_eye[1] + (1.0 - a) * ly,
                    a * best_eye[2] + (1.0 - a) * lr,
                )
        self._last_eye_roi = best_eye
        return best_eye

    def _suppress_glint(self, work: np.ndarray, eye_mask: np.ndarray) -> np.ndarray:
        """Track persistent corneal glint and patch-fill only its tiny bounding box (~0.05 ms)."""
        cfg = self.config
        rh, rw = work.shape[:2]
        d = max(1, cfg.glint_dilate_px)

        gmask = (work >= cfg.glint_threshold) & (eye_mask > 0)
        ys, xs = np.nonzero(gmask)
        if xs.size > 0:
            # Update persistent glint centroid & radius with EMA
            gx, gy = float(xs.mean()), float(ys.mean())
            gr = max(2.0, math.sqrt(float(xs.size) / math.pi))
            if self._glint_pos is not None and math.hypot(gx - self._glint_pos[0], gy - self._glint_pos[1]) < 12.0:
                self._glint_pos = (
                    0.35 * gx + 0.65 * self._glint_pos[0],
                    0.35 * gy + 0.65 * self._glint_pos[1],
                    0.35 * gr + 0.65 * self._glint_pos[2],
                )
            else:
                self._glint_pos = (gx, gy, gr)
            self._glint_age = 0

            # Operate only on the tiny bounding box around the detected glint pixels
            pad = d + 4
            x0 = max(0, int(xs.min()) - pad)
            y0 = max(0, int(ys.min()) - pad)
            x1 = min(rw, int(xs.max()) + pad + 1)
            y1 = min(rh, int(ys.max()) + pad + 1)
            sub_g = gmask[y0:y1, x0:x1].astype(np.uint8)
            k_in, k_out = self._get_glint_kernels(d)
            inner = cv2.dilate(sub_g, k_in)
            outer = cv2.dilate(sub_g, k_out)
            ring = (outer > 0) & (inner == 0) & (eye_mask[y0:y1, x0:x1] > 0)
            sub_w = work[y0:y1, x0:x1]
            if np.any(ring):
                sub_w[inner > 0] = int(np.median(sub_w[ring]))
            return work

        # If the glint dimmed slightly below threshold, suppress the persistent location briefly
        if self._glint_pos is not None and self._glint_age < cfg.glint_persistence_frames:
            self._glint_age += 1
            gx, gy, gr = self._glint_pos
            r_in = int(round(gr + d))
            r_out = r_in + 3
            x0 = max(0, int(gx) - r_out - 1)
            y0 = max(0, int(gy) - r_out - 1)
            x1 = min(rw, int(gx) + r_out + 2)
            y1 = min(rh, int(gy) + r_out + 2)
            if x1 > x0 and y1 > y0:
                sub_w = work[y0:y1, x0:x1]
                yy, xx = np.ogrid[y0:y1, x0:x1]
                dist2 = (xx - gx) ** 2 + (yy - gy) ** 2
                inner = dist2 <= (r_in * r_in)
                ring = (dist2 > (r_in * r_in)) & (dist2 <= (r_out * r_out)) & (eye_mask[y0:y1, x0:x1] > 0)
                if np.any(ring):
                    sub_w[inner] = int(np.median(sub_w[ring]))
        return work

    def _segment(self, blurred: np.ndarray, eye_mask: np.ndarray) -> np.ndarray:
        cfg = self.config
        if not cfg.auto_threshold:
            thresh_val = float(cfg.manual_threshold)
        else:
            hist = cv2.calcHist([blurred], [0], eye_mask, [256], [0, 256]).ravel()
            total = int(hist.sum())
            if total < 25:
                return np.zeros_like(blurred)
            otsu_t, p05, p10, p75, p98 = _otsu_and_percentiles_from_hist(hist, total)
            if cfg.mode == "bright":
                midpoint = 0.5 * (p10 + p98)
                thresh_val = max(
                    otsu_t + 0.15 * max(0.0, p98 - otsu_t),
                    0.5 * (otsu_t + midpoint),
                    p10 + cfg.threshold_offset,
                )
            else:
                # Dark-pupil mode: separate jet-black pupil (p05) from medium-dark iris (p75),
                # ignoring bright eyelid/glint pixels that would pull Otsu too high.
                dark_hist = hist.copy()
                dark_hist[180:] = 0
                dark_tot = int(dark_hist.sum())
                if dark_tot >= 25:
                    d_otsu, d_p05, _, d_p75, _ = _otsu_and_percentiles_from_hist(dark_hist, dark_tot)
                    midpoint = 0.5 * (d_p05 + d_p75)
                    # Floor at d_p05 + 10 so maximally dilated dark pupils (where p75 is also pupil) never vanish
                    thresh_val = max(d_p05 + 10.0, min(d_otsu, midpoint, d_p75 - cfg.threshold_offset))
                else:
                    thresh_val = max(p05 + 10.0, min(otsu_t, p75 - cfg.threshold_offset))

        t_int = int(round(min(254.0, max(1.0, thresh_val))))
        ttype = cv2.THRESH_BINARY if cfg.mode == "bright" else cv2.THRESH_BINARY_INV
        _, mask = cv2.threshold(blurred, t_int, 255, ttype)
        cv2.bitwise_and(mask, eye_mask, dst=mask)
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

        # Stage 1: Track eyeball circle/ellipse and build strictly-inside-eyeball mask
        aspect = float(np.clip(cfg.eyeball_aspect_ratio, 0.4, 1.5))
        if cfg.use_eyeball_mask:
            ex, ey, er = self._find_eyeball(crop)
            eye_mask = np.zeros((rh, rw), dtype=np.uint8)
            rx_m = max(6, int(round(er * cfg.eyeball_mask_shrink)))
            ry_m = max(6, int(round(er * aspect * cfg.eyeball_mask_shrink)))
            cv2.ellipse(eye_mask, (int(round(ex)), int(round(ey))), (rx_m, ry_m), 0, 0, 360, 255, -1)
        else:
            ex, ey, er = rw * 0.5, rh * 0.5, min(rw, rh) * 0.45
            eye_mask = np.full((rh, rw), 255, dtype=np.uint8)

        # Stage 2a: Persistent patch-only glint suppression inside eyeball
        work = crop.copy()
        if cfg.suppress_glint:
            work = self._suppress_glint(work, eye_mask)

        # Stage 2b: Mild blur + histogram Otsu thresholding strictly inside eyeball mask
        k = cfg.blur_ksize
        if k >= 3:
            blurred = cv2.GaussianBlur(work, (k | 1, k | 1), 0)
        else:
            blurred = work

        mask = self._segment(blurred, eye_mask)

        mk = cfg.morph_ksize
        if mk >= 3:
            k_open, k_close = self._get_morph_kernels(mk)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        # Stage 2c: Score candidate contours & fit ellipse
        mask_r = max(6.0, er * cfg.eyeball_mask_shrink) if cfg.use_eyeball_mask else min(rw, rh) * 0.45
        best = self._find_best_candidate(mask, ex, ey, mask_r)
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
                eye_aspect=aspect,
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
            eye_aspect=aspect,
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

            if cfg.fit_shape == "circle":
                cfit = _fit_circle(fit_pts)
                if cfit is None:
                    continue
                ecx, ecy, radius, norm_res = cfit
                major = 2.0 * radius
                minor = 2.0 * radius
                angle = 0.0
                aspect = 1.0
                ellipse_area = math.pi * radius * radius
            else:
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
                norm_res = 0.0

            if ellipse_area < cfg.min_area_px or ellipse_area > cfg.max_area_px:
                continue

            # Reject small eyelid/tear-duct reflections sitting on the outer rim of the eyeball mask,
            # while allowing genuinely large dilated pupils to approach the rim.
            dist_center = math.hypot(ecx - ex, ecy - ey)
            if ellipse_area < cfg.small_rim_reject_area_px and (dist_center + minor * 0.5) >= (er - 2.0):
                continue

            fill_ratio = min(area, ellipse_area) / max(area, ellipse_area)
            dist_norm = dist_center / max_dist
            proximity = max(0.0, 1.0 - dist_norm)

            if cfg.fit_shape == "circle":
                circle_fit_score = max(0.0, 1.0 - 2.5 * norm_res)
                confidence = float(
                    np.clip(
                        0.40 * min(circularity, 1.0) + 0.35 * fill_ratio + 0.25 * circle_fit_score,
                        0.0,
                        1.0,
                    )
                )
            else:
                confidence = float(
                    np.clip(0.45 * min(circularity, 1.0) + 0.35 * fill_ratio + 0.20 * aspect, 0.0, 1.0)
                )
            area_weight = min(1.0, math.sqrt(ellipse_area) / max(er * 0.8, 1.0))
            score = confidence * (0.50 + 0.30 * proximity + 0.20 * area_weight)

            if score > best_score:
                best_score = score
                best_result = (ecx, ecy, major, minor, angle, ellipse_area, confidence)

        return best_result
