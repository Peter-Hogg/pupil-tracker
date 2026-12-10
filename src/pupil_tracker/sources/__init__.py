"""Frame source abstractions and implementations."""

from .base import FrameSource
from .folder import FolderReplaySource
from .opencv_cam import OpenCVCameraSource
from .spinnaker import SpinnakerCameraSource
from .video import VideoFileSource

__all__ = [
    "FrameSource",
    "FolderReplaySource",
    "OpenCVCameraSource",
    "SpinnakerCameraSource",
    "VideoFileSource",
]
