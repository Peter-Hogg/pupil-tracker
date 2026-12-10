"""Offline image-folder replay source with configurable FPS and looping."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

import cv2

from pupil_tracker.types import Frame
from .base import FrameSource

_NATURAL_RE = re.compile(r"(\d+)")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _natural_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _NATURAL_RE.split(path.name)]


class FolderReplaySource(FrameSource):
    """Replays a folder of grayscale/color images at a target FPS (or full speed if fps<=0)."""

    def __init__(
        self,
        folder: str | Path,
        fps: float = 30.0,
        loop: bool = True,
    ) -> None:
        self.folder = Path(folder)
        self.fps = float(fps)
        self.loop = bool(loop)
        self._paths: list[Path] = []
        self._cursor: int = 0
        self._emitted: int = 0
        self._next_deadline: float = 0.0
        self._t0: float = 0.0
        self.paused: bool = False

    @property
    def total_frames(self) -> int:
        return len(self._paths)

    @property
    def cursor(self) -> int:
        return self._cursor

    def seek(self, index: int) -> None:
        if self._paths:
            self._cursor = max(0, min(index, len(self._paths) - 1))

    def open(self) -> None:
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Frame folder does not exist: {self.folder}")
        self._paths = sorted(
            (p for p in self.folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
            key=_natural_key,
        )
        if not self._paths:
            raise FileNotFoundError(f"No image files found in: {self.folder}")
        self._cursor = 0
        self._emitted = 0
        self._t0 = time.perf_counter()
        self._next_deadline = self._t0

    def read(self) -> Optional[Frame]:
        if not self._paths:
            return None

        if self.fps > 0:
            now = time.perf_counter()
            if now < self._next_deadline:
                time.sleep(self._next_deadline - now)
            self._next_deadline = max(time.perf_counter(), self._next_deadline) + (1.0 / self.fps)

        if self._cursor >= len(self._paths):
            if not self.loop:
                return None
            self._cursor = 0

        path = self._paths[self._cursor]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Failed to read image: {path}")

        frame_idx = self._emitted
        ts = time.perf_counter() - self._t0
        if not self.paused:
            self._cursor += 1
            self._emitted += 1

        return Frame(index=frame_idx, timestamp_s=ts, image=img, source_name=path.name)

    def close(self) -> None:
        self._paths.clear()
