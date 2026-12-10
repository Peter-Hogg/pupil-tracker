"""Quantitative QC, per-stage latency profiling, and visual accuracy diagnostics."""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from pupil_tracker.sources.folder import FolderReplaySource
from pupil_tracker.trackers.classical import ClassicalPupilTracker, ClassicalTrackerConfig
from pupil_tracker.types import Frame, PupilMeasurement, ROI


@dataclass
class FrameQC:
    frame_index: int
    filename: str
    gt_blink: int
    gt_area: float
    gt_cx: float
    gt_cy: float
    pred_valid: bool
    pred_area: float
    pred_cx: float
    pred_cy: float
    pred_major: float
    pred_minor: float
    pred_angle: float
    confidence: float
    iou: float
    dice: float
    center_err_px: float
    area_err_px: float
    area_rel_err: float
    total_ms: float
    glint_ms: float
    seg_ms: float
    fit_ms: float


def _ellipse_mask(h: int, w: int, m: PupilMeasurement) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if not m.valid:
        return mask
    center = (int(round(m.center_x)), int(round(m.center_y)))
    axes = (max(1, int(round(m.major_axis * 0.5))), max(1, int(round(m.minor_axis * 0.5))))
    # cv2.fitEllipse returns (major, minor) order depending on angle; reconstruct exact ellipse
    cv2.ellipse(mask, ((m.center_x, m.center_y), (m.minor_axis, m.major_axis), m.angle_deg), 255, -1)
    if mask.sum() == 0:
        cv2.ellipse(mask, center, axes, m.angle_deg, 0, 360, 255, -1)
    return mask


def _profile_single_frame(
    tracker: ClassicalPupilTracker,
    frame: Frame,
    roi: ROI,
) -> tuple[PupilMeasurement, float, float, float]:
    """Run tracker and measure stage timings (eyeball+glint, segmentation, fit)."""
    cfg = tracker.config
    img = frame.image
    h_full, w_full = img.shape[:2]
    c_roi = roi.clamp(w_full, h_full)
    crop = img[c_roi.y : c_roi.y + c_roi.h, c_roi.x : c_roi.x + c_roi.w]
    rh, rw = crop.shape[:2]

    # Measure eyeball detection + glint stage
    t0 = time.perf_counter()
    if cfg.use_eyeball_mask:
        ex, ey, er = tracker._find_eyeball(crop)
        eye_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.circle(
            eye_mask,
            (int(round(ex)), int(round(ey))),
            max(6, int(round(er * cfg.eyeball_mask_shrink))),
            255,
            -1,
        )
    else:
        eye_mask = np.full((rh, rw), 255, dtype=np.uint8)
    work = crop.copy()
    if cfg.suppress_glint:
        work = tracker._suppress_glint(work, eye_mask)
    t1 = time.perf_counter()

    # Measure blur + threshold + morph
    k = cfg.blur_ksize
    blurred = cv2.GaussianBlur(work, (k | 1, k | 1), 0) if k >= 3 else work
    mask = tracker._segment(blurred, eye_mask)
    mk = cfg.morph_ksize
    if mk >= 3:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk + 2, mk + 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    t2 = time.perf_counter()

    m = tracker.track(frame, roi=roi)
    glint_ms = (t1 - t0) * 1000.0
    seg_ms = (t2 - t1) * 1000.0
    fit_ms = max(0.0, m.processing_ms - glint_ms - seg_ms)
    return m, glint_ms, seg_ms, fit_ms


def _load_gt_csv(csv_path: Optional[Path]) -> dict[str, dict[str, int]]:
    if csv_path is None or not csv_path.is_file():
        return {}
    meta: dict[str, dict[str, int]] = {}
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            meta[row["filename"]] = {
                "blink": int(row.get("blink", 0)),
                "roi_x": int(row.get("roi_x", 85)),
                "roi_y": int(row.get("roi_y", 60)),
                "roi_w": int(row.get("roi_w", 128)),
            }
    return meta


def _render_qc_tile(
    img: np.ndarray,
    roi: ROI,
    gt_mask: Optional[np.ndarray],
    rec: FrameQC,
    label: str,
    tile_size: int = 220,
) -> np.ndarray:
    c = roi.clamp(img.shape[1], img.shape[0])
    crop = img[c.y : c.y + c.h, c.x : c.x + c.w]
    bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

    # Scale up cleanly for visibility
    scale = tile_size / max(c.w, c.h)
    vis = cv2.resize(bgr, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)

    # Draw GT contour in RED
    if gt_mask is not None:
        gt_crop = gt_mask[c.y : c.y + c.h, c.x : c.x + c.w]
        gt_up = cv2.resize(gt_crop, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(gt_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (60, 60, 255), 2)

    # Draw predicted ellipse in GREEN
    if rec.pred_valid:
        cx = (rec.pred_cx - c.x) * scale
        cy = (rec.pred_cy - c.y) * scale
        maj = rec.pred_major * scale
        minr = rec.pred_minor * scale
        cv2.ellipse(vis, ((cx, cy), (minr, maj), rec.pred_angle), (60, 255, 80), 2)
        cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), (60, 255, 80), cv2.MARKER_CROSS, 8, 1)

    # Footer bar with metrics
    bar = np.full((42, tile_size, 3), 24, dtype=np.uint8)
    line1 = f"{label} #{rec.frame_index}"
    if rec.pred_valid and np.isfinite(rec.iou):
        line2 = f"IoU={rec.iou:.2f} A={rec.pred_area:.0f}/{rec.gt_area:.0f}"
    elif rec.pred_valid:
        line2 = f"A={rec.pred_area:.0f} conf={rec.confidence:.2f}"
    else:
        line2 = f"MISSED (GT A={rec.gt_area:.0f})"
    cv2.putText(bar, line1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(bar, line2, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 235, 255), 1, cv2.LINE_AA)
    return np.vstack([vis, bar])


def run_qc(
    folder: Path,
    roi: ROI,
    tracker_cfg: ClassicalTrackerConfig,
    out_dir: Path,
    gt_masks_dir: Optional[Path] = None,
    gt_csv_path: Optional[Path] = None,
) -> dict[str, float]:
    """Run full QC evaluation and save CSV + visual montage to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_meta = _load_gt_csv(gt_csv_path)

    source = FolderReplaySource(folder=folder, fps=0.0, loop=False)
    tracker = ClassicalPupilTracker(tracker_cfg)
    records: list[FrameQC] = []
    frame_paths: dict[int, Path] = {}

    with source:
        for i, p in enumerate(source._paths):
            frame_paths[i] = p
        while True:
            frame = source.read()
            if frame is None:
                break
            m, glint_ms, seg_ms, fit_ms = _profile_single_frame(tracker, frame, roi)

            meta = gt_meta.get(frame.source_name, {})
            gt_blink = int(meta.get("blink", 0))
            gt_area = float("nan")
            gt_cx = float("nan")
            gt_cy = float("nan")
            iou = float("nan")
            dice = float("nan")
            center_err = float("nan")
            area_err = float("nan")
            area_rel = float("nan")

            if gt_masks_dir is not None:
                mask_path = gt_masks_dir / (Path(frame.source_name).stem + ".png")
                if mask_path.is_file():
                    raw_m = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                    gt_bin = (raw_m[:, :, 2] > 0) if raw_m.ndim == 3 else (raw_m > 0)
                    gt_area = float(gt_bin.sum())
                    if gt_area > 0:
                        ys, xs = np.nonzero(gt_bin)
                        gt_cx = float(xs.mean())
                        gt_cy = float(ys.mean())
                        if m.valid:
                            pred_bin = _ellipse_mask(frame.image.shape[0], frame.image.shape[1], m) > 0
                            inter = float(np.logical_and(gt_bin, pred_bin).sum())
                            union = float(np.logical_or(gt_bin, pred_bin).sum())
                            iou = inter / union if union > 0 else 0.0
                            denom = gt_area + float(pred_bin.sum())
                            dice = (2.0 * inter / denom) if denom > 0 else 0.0
                            center_err = math.hypot(m.center_x - gt_cx, m.center_y - gt_cy)
                            area_err = m.area_px - gt_area
                            area_rel = abs(area_err) / gt_area

            records.append(
                FrameQC(
                    frame_index=frame.index,
                    filename=frame.source_name,
                    gt_blink=gt_blink,
                    gt_area=gt_area,
                    gt_cx=gt_cx,
                    gt_cy=gt_cy,
                    pred_valid=m.valid,
                    pred_area=m.area_px,
                    pred_cx=m.center_x,
                    pred_cy=m.center_y,
                    pred_major=m.major_axis,
                    pred_minor=m.minor_axis,
                    pred_angle=m.angle_deg,
                    confidence=m.confidence,
                    iou=iou,
                    dice=dice,
                    center_err_px=center_err,
                    area_err_px=area_err,
                    area_rel_err=area_rel,
                    total_ms=m.processing_ms,
                    glint_ms=glint_ms,
                    seg_ms=seg_ms,
                    fit_ms=fit_ms,
                )
            )

    # Save per-frame QC CSV
    csv_out = out_dir / "qc_metrics.csv"
    with csv_out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame_index",
                "filename",
                "gt_blink",
                "gt_area",
                "pred_valid",
                "pred_area",
                "area_err_px",
                "area_rel_err",
                "center_err_px",
                "iou",
                "dice",
                "confidence",
                "total_ms",
                "glint_ms",
                "seg_ms",
                "fit_ms",
            ]
        )
        for r in records:
            w.writerow(
                [
                    r.frame_index,
                    r.filename,
                    r.gt_blink,
                    f"{r.gt_area:.1f}",
                    int(r.pred_valid),
                    f"{r.pred_area:.1f}",
                    f"{r.area_err_px:.1f}",
                    f"{r.area_rel_err:.4f}",
                    f"{r.center_err_px:.2f}",
                    f"{r.iou:.4f}",
                    f"{r.dice:.4f}",
                    f"{r.confidence:.3f}",
                    f"{r.total_ms:.3f}",
                    f"{r.glint_ms:.3f}",
                    f"{r.seg_ms:.3f}",
                    f"{r.fit_ms:.3f}",
                ]
            )

    # Compute summary stats
    tot_ms = np.array([r.total_ms for r in records])
    glint_ms_a = np.array([r.glint_ms for r in records])
    seg_ms_a = np.array([r.seg_ms for r in records])
    fit_ms_a = np.array([r.fit_ms for r in records])

    non_blink = [r for r in records if r.gt_blink == 0 and (not np.isfinite(r.gt_area) or r.gt_area > 0)]
    blinks = [r for r in records if r.gt_blink == 1 or (np.isfinite(r.gt_area) and r.gt_area == 0)]
    valid_gt = [r for r in non_blink if r.pred_valid and np.isfinite(r.iou)]
    missed_gt = [r for r in non_blink if not r.pred_valid]

    summary: dict[str, float] = {
        "total_frames": float(len(records)),
        "non_blink_frames": float(len(non_blink)),
        "blink_frames": float(len(blinks)),
        "valid_rate_pct": 100.0 * sum(1 for r in non_blink if r.pred_valid) / max(len(non_blink), 1),
        "median_ms": float(np.median(tot_ms)),
        "p95_ms": float(np.percentile(tot_ms, 95)),
        "p99_ms": float(np.percentile(tot_ms, 99)),
        "max_ms": float(np.max(tot_ms)),
        "glint_median_ms": float(np.median(glint_ms_a)),
        "seg_median_ms": float(np.median(seg_ms_a)),
        "fit_median_ms": float(np.median(fit_ms_a)),
    }

    if valid_gt:
        gt_a = np.array([r.gt_area for r in valid_gt])
        pr_a = np.array([r.pred_area for r in valid_gt])
        ious = np.array([r.iou for r in valid_gt])
        cerr = np.array([r.center_err_px for r in valid_gt])
        aerr = pr_a - gt_a
        r_corr = float(np.corrcoef(gt_a, pr_a)[0, 1]) if gt_a.size > 1 else float("nan")
        summary.update(
            {
                "pearson_r": r_corr,
                "r2": r_corr * r_corr if np.isfinite(r_corr) else float("nan"),
                "area_mae_px": float(np.mean(np.abs(aerr))),
                "area_bias_px": float(np.mean(aerr)),
                "area_median_rel_err_pct": float(100.0 * np.median(np.abs(aerr) / gt_a)),
                "center_median_err_px": float(np.median(cerr)),
                "center_p95_err_px": float(np.percentile(cerr, 95)),
                "iou_median": float(np.median(ious)),
                "iou_p10": float(np.percentile(ious, 10)),
            }
        )

    # Render 4x4 visual QC montage (Best, Median, Worst, Missed)
    if valid_gt:
        by_iou = sorted(valid_gt, key=lambda r: r.iou, reverse=True)
        n = len(by_iou)
        best_4 = by_iou[:4]
        mid_idx = n // 2
        med_4 = by_iou[max(0, mid_idx - 2) : mid_idx + 2]
        worst_4 = by_iou[-4:]
        miss_4 = missed_gt[:4] if missed_gt else by_iou[-8:-4]

        rows_spec = [
            ("BEST", best_4),
            ("MED", med_4),
            ("WORST", worst_4),
            ("MISS" if missed_gt else "LOW", miss_4),
        ]
        grid_rows = []
        for tag, group in rows_spec:
            tiles = []
            for r in group[:4]:
                img = cv2.imread(str(frame_paths[r.frame_index]), cv2.IMREAD_GRAYSCALE)
                gt_mask = None
                if gt_masks_dir is not None:
                    mp = gt_masks_dir / (Path(r.filename).stem + ".png")
                    if mp.is_file():
                        rm = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
                        gt_mask = rm[:, :, 2] if rm.ndim == 3 else rm
                tiles.append(_render_qc_tile(img, roi, gt_mask, r, tag))
            while len(tiles) < 4:
                tiles.append(np.full_like(tiles[0], 20))
            grid_rows.append(np.hstack(tiles))
        montage = np.vstack(grid_rows)
        cv2.imwrite(str(out_dir / "qc_montage.png"), montage)

    _render_summary_plots(records, summary, out_dir / "qc_summary_plots.png")
    return summary


def _render_summary_plots(
    records: list[FrameQC],
    summary: dict[str, float],
    out_path: Path,
) -> None:
    """Render a 3-panel QC summary figure (time series, GT vs Pred scatter, latency histogram)."""
    W, H = 1650, 520
    canvas = np.full((H, W, 3), 20, dtype=np.uint8)
    pad_t, pad_b, pad_l, pad_r = 55, 55, 65, 25

    def _draw_panel_box(x0: int, y0: int, x1: int, y1: int, title: str, xlabel: str, ylabel: str):
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (32, 32, 36), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (90, 90, 100), 1)
        cv2.putText(canvas, title, (x0, y0 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, xlabel, ((x0 + x1) // 2 - 45, y1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 185), 1, cv2.LINE_AA)
        cv2.putText(canvas, ylabel, (x0 - 55, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 185), 1, cv2.LINE_AA)

    # Panel 1: Time series (GT red vs Pred cyan)
    p1 = (pad_l, pad_t, 760, H - pad_b)
    _draw_panel_box(*p1, "Pupil Area Trace: Ground Truth (Red) vs Predicted (Cyan)", "Frame Index", "px^2")
    n = max(1, len(records))
    gt_vals = np.array([r.gt_area for r in records], dtype=float)
    pr_vals = np.array([r.pred_area if r.pred_valid else np.nan for r in records], dtype=float)
    finite_all = np.concatenate([gt_vals[np.isfinite(gt_vals)], pr_vals[np.isfinite(pr_vals)]])
    ymax = max(500.0, float(np.max(finite_all)) * 1.08) if finite_all.size else 2500.0
    x0, y0, x1, y1 = p1
    pw, ph = x1 - x0, y1 - y0
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(y1 - frac * ph)
        cv2.line(canvas, (x0, yy), (x1, yy), (48, 48, 54), 1)
        cv2.putText(canvas, f"{frac * ymax:.0f}", (x0 - 52, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 165), 1, cv2.LINE_AA)

    def _draw_trace(vals: np.ndarray, color: tuple[int, int, int], thickness: int):
        prev = None
        for i, v in enumerate(vals):
            if not np.isfinite(v):
                prev = None
                continue
            px = int(x0 + (i / max(n - 1, 1)) * pw)
            py = int(y1 - np.clip(v / ymax, 0.0, 1.0) * ph)
            if prev is not None:
                cv2.line(canvas, prev, (px, py), color, thickness, cv2.LINE_AA)
            prev = (px, py)

    _draw_trace(gt_vals, (80, 80, 240), 2)
    _draw_trace(pr_vals, (240, 220, 40), 1)

    # Panel 2: Scatter GT vs Pred
    p2 = (835, pad_t, 1215, H - pad_b)
    r_val = summary.get("pearson_r", float("nan"))
    r2_val = summary.get("r2", float("nan"))
    _draw_panel_box(*p2, f"GT vs Pred Area (r={r_val:.3f}, R2={r2_val:.3f})", "GT Area (px^2)", "Pred")
    x0, y0, x1, y1 = p2
    pw, ph = x1 - x0, y1 - y0
    cv2.line(canvas, (x0, y1), (x1, y0), (110, 110, 120), 1, cv2.LINE_AA)
    for r in records:
        if r.pred_valid and np.isfinite(r.gt_area) and np.isfinite(r.pred_area):
            px = int(x0 + np.clip(r.gt_area / ymax, 0.0, 1.0) * pw)
            py = int(y1 - np.clip(r.pred_area / ymax, 0.0, 1.0) * ph)
            cv2.circle(canvas, (px, py), 2, (235, 210, 50), -1)
    cv2.putText(canvas, f"0", (x0 - 15, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 165), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{ymax:.0f}", (x1 - 35, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 165), 1, cv2.LINE_AA)

    # Panel 3: Processing Latency Histogram
    p3 = (1285, pad_t, W - pad_r, H - pad_b)
    med_ms = summary.get("median_ms", 0.0)
    max_ms = summary.get("max_ms", 0.0)
    _draw_panel_box(*p3, f"Latency (med={med_ms:.2f}ms, max={max_ms:.2f}ms)", "Time (ms)", "Count")
    x0, y0, x1, y1 = p3
    pw, ph = x1 - x0, y1 - y0
    lat = np.array([r.total_ms for r in records], dtype=float)
    xmax_ms = max(3.0, math.ceil(float(np.max(lat)) * 2.0) / 2.0) if lat.size else 5.0
    counts, edges = np.histogram(lat, bins=30, range=(0.0, xmax_ms))
    cmax = max(1, int(counts.max()))
    for bi, c in enumerate(counts):
        bx0 = int(x0 + (edges[bi] / xmax_ms) * pw)
        bx1 = int(x0 + (edges[bi + 1] / xmax_ms) * pw) - 1
        by = int(y1 - (c / cmax) * (ph * 0.92))
        cv2.rectangle(canvas, (bx0, by), (max(bx0, bx1), y1), (80, 210, 120), -1)
    # Median line
    mx = int(x0 + (med_ms / xmax_ms) * pw)
    cv2.line(canvas, (mx, y0), (mx, y1), (80, 100, 255), 2)
    for tick in (0.0, xmax_ms * 0.5, xmax_ms):
        tx = int(x0 + (tick / xmax_ms) * pw)
        cv2.putText(canvas, f"{tick:.1f}", (tx - 12, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 165), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)
