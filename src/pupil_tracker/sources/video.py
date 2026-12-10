"""Video file replay source (.avi, .mp4, .mkv, etc.) with configurable FPS and looping."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2

from pupil_tracker.types import Frame
from .base import FrameSource


class VideoFileSource(FrameSource):
    """Replays a video file at native/target FPS (or full speed if fps <= 0)."""

    def __init__(
        self,
        video_path: str | Path,
        fps: Optional[float] = None,
        loop: bool = True,
    ) -> None:
        self.video_path = Path(video_path)
        self.fps = fps  # None = use native video FPS; <= 0 = full speed
        self.loop = bool(loop)
        self._cap: Optional[cv2.VideoCapture] = None
        self._effective_fps: float = 30.0
        self._total_frames: int = 0
        self._cursor: int = 0
        self._emitted: int = 0
        self._t0: float = 0.0
        self._next_deadline: float = 0.0
        self._last_img = None
        self.paused: bool = False

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def open(self) -> None:
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file does not exist: {self.video_path}")
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {self.video_path}")
        self._cap = cap
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._effective_fps = native_fps if self.fps is None else float(self.fps)
        self._total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._cursor = 0
        self._emitted = 0
        self._t0 = time.perf_counter()
        self._next_deadline = self._t0
        self._last_img = None

    def read(self) -> Optional[Frame]:
        if self._cap is None:
            return None

        if self._effective_fps > 0:
            now = time.perf_counter()
            if now < self._next_deadline:
                time.sleep(self._next_deadline - now)
            self._next_deadline = max(time.perf_counter(), self._next_deadline) + (
                1.0 / self._effective_fps
            )

        if self.paused and self._last_img is not None:
            return Frame(
                index=self._emitted,
                timestamp_s=time.perf_counter() - self._t0,
                image=self._last_img,
                source_name=f"{self.video_path.name}#{self._cursor}",
            )

        ok, img = self._cap.read()
        if not ok or img is None:
            if not self.loop:
                return None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._cursor = 0
            ok, img = self._cap.read()
            if not ok or img is None:
                return None

        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        self._last_img = img
        idx = self._emitted
        frame_num = self._cursor
        self._cursor += 1
        self._emitted += 1
        return Frame(
            index=idx,
            timestamp_s=time.perf_counter() - self._t0,
            image=img,
            source_name=f"{self.video_path.name}#{frame_num}",
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
