"""Generic USB/UVC camera source via OpenCV VideoCapture."""

from __future__ import annotations

import platform
import time
from typing import Optional

import cv2

from pupil_tracker.types import Frame
from .base import FrameSource


class OpenCVCameraSource(FrameSource):
    """Captures grayscale frames from a standard USB camera (Windows DirectShow or Linux V4L2)."""

    def __init__(
        self,
        camera_index: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[float] = None,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._index = 0
        self._t0 = 0.0

    def open(self) -> None:
        api = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_index, api)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open OpenCV camera index {self.camera_index}")
        if self.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps is not None:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        # Minimize internal driver buffer to keep latency low
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._index = 0
        self._t0 = time.perf_counter()

    def read(self) -> Optional[Frame]:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        idx = self._index
        self._index += 1
        return Frame(
            index=idx,
            timestamp_s=time.perf_counter() - self._t0,
            image=frame,
            source_name=f"cv_cam_{self.camera_index}",
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
