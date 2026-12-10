"""Threaded real-time capture -> track -> trigger -> async CSV logging pipeline."""

from __future__ import annotations

import csv
import gc
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from pupil_tracker.roi_tracker import DynamicROIFollower, ROIFollowerConfig
from pupil_tracker.sources.base import FrameSource
from pupil_tracker.trackers.base import PupilTracker
from pupil_tracker.triggers.outputs import MockTrigger, TriggerOutput
from pupil_tracker.triggers.state_machine import TriggerStateMachine
from pupil_tracker.types import Frame, PupilMeasurement, ROI, TriggerStatus


@dataclass(slots=True)
class PipelinePacket:
    """Bundled output delivered to GUI subscribers or callbacks."""

    frame: Frame
    roi: Optional[ROI]
    measurement: PupilMeasurement
    trigger: TriggerStatus


class RealTimePipeline:
    """Decoupled capture + processing pipeline with drop-oldest frame buffering.

    Capture runs on a dedicated thread and pushes into a size-1 drop-oldest queue so
    the tracker + trigger thread always operates on the newest frame with minimal lag.
    """

    def __init__(
        self,
        source: FrameSource,
        tracker: PupilTracker,
        trigger_sm: TriggerStateMachine,
        trigger_out: Optional[TriggerOutput] = None,
        roi: Optional[ROI] = None,
        roi_follower: Optional[DynamicROIFollower] = None,
        csv_path: Optional[str | Path] = None,
        on_packet: Optional[Callable[[PipelinePacket], None]] = None,
    ) -> None:
        self.source = source
        self.tracker = tracker
        self.trigger_sm = trigger_sm
        self.trigger_out = trigger_out or MockTrigger()
        self.on_packet = on_packet
        self.roi_follower = roi_follower or DynamicROIFollower(ROIFollowerConfig(enabled=True))

        self._roi_lock = threading.Lock()
        self._roi: Optional[ROI] = roi
        self.roi_follower.sync_manual(roi)

        self._csv_path = Path(csv_path) if csv_path else None
        self._stop_event = threading.Event()
        self._frame_queue: queue.Queue[Frame] = queue.Queue(maxsize=1)
        self._log_queue: queue.Queue[Optional[PipelinePacket]] = queue.Queue(maxsize=2048)

        self._capture_thread: Optional[threading.Thread] = None
        self._process_thread: Optional[threading.Thread] = None
        self._logger_thread: Optional[threading.Thread] = None

        self.dropped_frames: int = 0
        self.processed_frames: int = 0

    def set_roi(self, roi: Optional[ROI]) -> None:
        with self._roi_lock:
            self._roi = roi
            self.roi_follower.sync_manual(roi)

    def get_roi(self) -> Optional[ROI]:
        with self._roi_lock:
            return self._roi

    def start(self) -> None:
        self._stop_event.clear()
        self.dropped_frames = 0
        self.processed_frames = 0
        self.source.open()
        self.trigger_out.open()

        if self._csv_path is not None:
            self._logger_thread = threading.Thread(
                target=self._logger_loop, name="csv-logger", daemon=True
            )
            self._logger_thread.start()

        self._process_thread = threading.Thread(
            target=self._process_loop, name="track-trigger", daemon=True
        )
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="frame-capture", daemon=True
        )
        self._process_thread.start()
        self._capture_thread.start()
        # Disable cyclic GC during active streaming to avoid 5-15 ms GC pause spikes
        gc.collect()
        gc.disable()

    def stop(self) -> None:
        self._stop_event.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
        if self._process_thread is not None:
            self._process_thread.join(timeout=2.0)
        if self._logger_thread is not None:
            try:
                self._log_queue.put_nowait(None)
            except queue.Full:
                pass
            self._logger_thread.join(timeout=2.0)
        self.trigger_out.close()
        self.source.close()
        gc.enable()
        gc.collect()

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            frame = self.source.read()
            if frame is None:
                self._stop_event.set()
                break
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                    self.dropped_frames += 1
                except queue.Empty:
                    pass
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                self.dropped_frames += 1

    def _process_loop(self) -> None:
        while not self._stop_event.is_set() or not self._frame_queue.empty():
            try:
                frame = self._frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            roi = self.get_roi()
            measurement = self.tracker.track(frame, roi=roi)
            trig = self.trigger_sm.update(measurement)
            if trig.fired:
                self.trigger_out.fire(frame.index, frame.timestamp_s)

            # Update dynamic ROI for next frame (frozen automatically on blinks)
            if roi is not None:
                fh, fw = frame.image.shape[:2]
                next_roi = self.roi_follower.update(roi, measurement, fw, fh)
                if next_roi is not None and next_roi != roi:
                    with self._roi_lock:
                        self._roi = next_roi
                    roi = next_roi

            self.processed_frames += 1
            packet = PipelinePacket(
                frame=frame,
                roi=roi,
                measurement=measurement,
                trigger=trig,
            )

            if self._csv_path is not None:
                try:
                    self._log_queue.put_nowait(packet)
                except queue.Full:
                    pass

            if self.on_packet is not None:
                self.on_packet(packet)

    def _logger_loop(self) -> None:
        assert self._csv_path is not None
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self._csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "frame_index",
                    "timestamp_s",
                    "source_name",
                    "valid",
                    "center_x",
                    "center_y",
                    "major_axis",
                    "minor_axis",
                    "angle_deg",
                    "area_px",
                    "smoothed_area_px",
                    "baseline_area_px",
                    "metric_value",
                    "confidence",
                    "is_blink",
                    "trigger_state_high",
                    "trigger_fired",
                    "processing_ms",
                ]
            )
            while True:
                pkt = self._log_queue.get()
                if pkt is None:
                    break
                m = pkt.measurement
                t = pkt.trigger
                writer.writerow(
                    [
                        m.frame_index,
                        f"{m.timestamp_s:.6f}",
                        pkt.frame.source_name,
                        int(m.valid),
                        f"{m.center_x:.3f}",
                        f"{m.center_y:.3f}",
                        f"{m.major_axis:.3f}",
                        f"{m.minor_axis:.3f}",
                        f"{m.angle_deg:.2f}",
                        f"{m.area_px:.2f}",
                        f"{t.smoothed_area_px:.2f}",
                        f"{t.baseline_area_px:.2f}",
                        f"{t.metric_value:.2f}",
                        f"{m.confidence:.3f}",
                        int(t.is_blink),
                        int(t.state_high),
                        int(t.fired),
                        f"{m.processing_ms:.3f}",
                    ]
                )
