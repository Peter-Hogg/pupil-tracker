"""CLI entry point for GUI demo and headless benchmarking."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np

from pupil_tracker.sources import (
    FolderReplaySource,
    OpenCVCameraSource,
    SpinnakerCameraSource,
    VideoFileSource,
)
from pupil_tracker.trackers import ClassicalPupilTracker, ClassicalTrackerConfig
from pupil_tracker.triggers import MockTrigger, SerialTTLTrigger, TriggerConfig, TriggerStateMachine
from pupil_tracker.types import ROI


def _parse_roi(roi_str: Optional[str]) -> Optional[ROI]:
    if not roi_str:
        return None
    parts = [int(v.strip()) for v in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be formatted as 'x,y,w,h'")
    return ROI(*parts)


def _build_source(args: argparse.Namespace):
    if args.source == "folder":
        if not args.folder:
            raise ValueError("--folder is required when --source=folder")
        return FolderReplaySource(
            folder=args.folder,
            fps=args.fps if args.command == "gui" else 0.0,
            loop=(args.command == "gui"),
        )
    if args.source == "video":
        if not args.video:
            raise ValueError("--video is required when --source=video")
        return VideoFileSource(
            video_path=args.video,
            fps=args.fps if args.command == "gui" else 0.0,
            loop=(args.command == "gui"),
        )
    if args.source == "opencv":
        return OpenCVCameraSource(camera_index=args.camera_index, fps=args.fps or None)
    if args.source == "spinnaker":
        return SpinnakerCameraSource(camera_index=args.camera_index, fps=args.fps or None)
    raise ValueError(f"Unknown source: {args.source}")


def _run_benchmark(args: argparse.Namespace) -> int:
    source = _build_source(args)
    roi = _parse_roi(args.roi) or ROI(95, 75, 105, 105)
    tracker = ClassicalPupilTracker(
        ClassicalTrackerConfig(
            mode=args.mode,
            fit_shape=args.fit_shape,
            threshold_offset=args.offset,
            eyeball_aspect_ratio=args.eye_aspect,
        )
    )
    trig_sm = TriggerStateMachine(
        TriggerConfig(
            metric=args.metric,
            threshold_on=args.threshold_on,
            threshold_off=args.threshold_off,
        )
    )
    trig_out = MockTrigger(verbose=False)

    times_ms: list[float] = []
    areas: list[float] = []
    valid_count = 0
    total_count = 0

    rows = []
    with source:
        while True:
            frame = source.read()
            if frame is None:
                break
            total_count += 1
            m = tracker.track(frame, roi=roi)
            t = trig_sm.update(m)
            if t.fired:
                trig_out.fire(frame.index, frame.timestamp_s)
            times_ms.append(m.processing_ms)
            if m.valid:
                valid_count += 1
                areas.append(m.area_px)
            if args.out:
                rows.append(
                    [
                        m.frame_index,
                        frame.source_name,
                        int(m.valid),
                        f"{m.center_x:.2f}",
                        f"{m.center_y:.2f}",
                        f"{m.area_px:.2f}",
                        f"{t.smoothed_area_px:.2f}",
                        f"{m.confidence:.3f}",
                        int(t.is_blink),
                        int(t.fired),
                        f"{m.processing_ms:.3f}",
                    ]
                )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "frame_index",
                    "source_name",
                    "valid",
                    "center_x",
                    "center_y",
                    "area_px",
                    "smoothed_area_px",
                    "confidence",
                    "is_blink",
                    "trigger_fired",
                    "processing_ms",
                ]
            )
            w.writerows(rows)

    arr_ms = np.array(times_ms, dtype=float)
    print(f"Processed frames : {total_count}")
    print(f"Valid fits       : {valid_count} ({100.0 * valid_count / max(total_count, 1):.1f}%)")
    if arr_ms.size:
        print(
            f"Track latency    : median={np.median(arr_ms):.3f} ms, "
            f"p95={np.percentile(arr_ms, 95):.3f} ms, "
            f"max={np.max(arr_ms):.3f} ms"
        )
    if areas:
        a = np.array(areas, dtype=float)
        print(
            f"Pupil area (px²) : min={np.min(a):.1f}, median={np.median(a):.1f}, max={np.max(a):.1f}"
        )
    print(f"Triggers fired   : {len(trig_out.events)}")
    if args.out:
        print(f"Saved trace CSV  : {args.out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="pupil-tracker")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("gui", "benchmark", "qc"):
        p = sub.add_parser(cmd_name)
        p.add_argument(
            "--source", choices=["folder", "video", "opencv", "spinnaker"], default="folder"
        )
        p.add_argument("--folder", type=str, default=None, help="Path to image folder")
        p.add_argument("--video", type=str, default=None, help="Path to video file (.avi/.mp4)")
        p.add_argument("--camera-index", type=int, default=0)
        p.add_argument("--fps", type=float, default=30.0)
        p.add_argument("--mode", choices=["bright", "dark"], default="bright")
        p.add_argument("--fit-shape", choices=["circle", "ellipse"], default="circle")
        p.add_argument("--eye-aspect", type=float, default=1.0, help="Eyeball mask aspect ry/rx (1.0=circle, ~0.7=ellipse)")
        p.add_argument("--offset", type=float, default=12.0, help="Min contrast floor above/below iris")
        p.add_argument("--roi", type=str, default="85,60,128,128", help="ROI as x,y,w,h")
        p.add_argument(
            "--metric",
            choices=["radius_px", "area_px", "pct_baseline"],
            default="radius_px",
            help="Units for trigger thresholds (radius_px compares in area space via pi*r^2)",
        )
        p.add_argument("--threshold-on", type=float, default=11.0)
        p.add_argument("--threshold-off", type=float, default=9.5)
        p.add_argument("--serial-port", type=str, default=None, help="e.g. COM3 or /dev/ttyACM0")
        p.add_argument("--out", type=str, default=None, help="Optional CSV or QC output directory")
        p.add_argument("--no-glint", action="store_true", help="Disable specular glint inpainting")
        if cmd_name == "qc":
            p.add_argument("--gt-masks", type=str, default=None, help="Directory of GT PNG masks")
            p.add_argument("--gt-csv", type=str, default=None, help="Path to annotations.csv")

    args = parser.parse_args()
    if args.command == "benchmark":
        return _run_benchmark(args)
    if args.command == "qc":
        from pupil_tracker.qc import run_qc

        if not args.folder:
            raise ValueError("--folder is required for qc")
        roi = _parse_roi(args.roi) or ROI(85, 60, 128, 128)
        cfg = ClassicalTrackerConfig(
            mode=args.mode,
            threshold_offset=args.offset,
            suppress_glint=not args.no_glint,
        )
        out_dir = Path(args.out) if args.out else Path("qc_report")
        summary = run_qc(
            folder=Path(args.folder),
            roi=roi,
            tracker_cfg=cfg,
            out_dir=out_dir,
            gt_masks_dir=Path(args.gt_masks) if args.gt_masks else None,
            gt_csv_path=Path(args.gt_csv) if args.gt_csv else None,
        )
        print("=== QC Summary ===")
        for k, v in summary.items():
            print(f"  {k:26s}: {v:.3f}")
        print(f"Saved QC artifacts to: {out_dir.resolve()}")
        return 0

    from pupil_tracker.gui import launch_gui

    source = _build_source(args)
    roi = _parse_roi(args.roi)
    tracker = ClassicalPupilTracker(
        ClassicalTrackerConfig(
            mode=args.mode,
            fit_shape=args.fit_shape,
            threshold_offset=args.offset,
            eyeball_aspect_ratio=args.eye_aspect,
        )
    )
    trig_sm = TriggerStateMachine(
        TriggerConfig(
            metric=args.metric,
            threshold_on=args.threshold_on,
            threshold_off=args.threshold_off,
        )
    )
    trig_out = (
        SerialTTLTrigger(args.serial_port) if args.serial_port else MockTrigger(verbose=True)
    )
    return launch_gui(
        source=source,
        tracker=tracker,
        trigger_sm=trig_sm,
        trigger_out=trig_out,
        initial_roi=roi,
        csv_path=args.out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
