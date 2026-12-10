"""Teledyne FLIR / Point Grey camera source via Spinnaker (PySpin).

Supports Grasshopper3, Blackfly, and other USB3 Vision / GigE cameras on Windows and Linux.
Requires the Teledyne FLIR Spinnaker SDK and matching `PySpin` Python wheel.
"""

from __future__ import annotations

import time
from typing import Optional

from pupil_tracker.types import Frame
from .base import FrameSource


class SpinnakerCameraSource(FrameSource):
    """Low-latency newest-only frame grabber for FLIR / Point Grey cameras via PySpin."""

    def __init__(
        self,
        camera_index: int = 0,
        serial_number: Optional[str] = None,
        exposure_us: Optional[float] = None,
        gain_db: Optional[float] = None,
        fps: Optional[float] = None,
        timeout_ms: int = 1000,
    ) -> None:
        self.camera_index = camera_index
        self.serial_number = serial_number
        self.exposure_us = exposure_us
        self.gain_db = gain_db
        self.fps = fps
        self.timeout_ms = timeout_ms

        self._pyspin = None
        self._system = None
        self._cam_list = None
        self._cam = None
        self._index = 0
        self._t0 = 0.0

    def open(self) -> None:
        try:
            import PySpin  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PySpin (Teledyne FLIR Spinnaker Python SDK) is not installed. "
                "Install the Spinnaker SDK + matching spinnaker_python wheel to use Grasshopper/FLIR cameras."
            ) from exc

        self._pyspin = PySpin
        self._system = PySpin.System.GetInstance()
        self._cam_list = self._system.GetCameras()
        if self._cam_list.GetSize() == 0:
            self.close()
            raise RuntimeError("No Spinnaker / Point Grey cameras detected.")

        if self.serial_number:
            self._cam = self._cam_list.GetBySerial(self.serial_number)
        else:
            self._cam = self._cam_list.GetByIndex(self.camera_index)

        self._cam.Init()

        # Configure stream buffer to NewestOnly so real-time tracking never lags behind
        s_nodemap = self._cam.GetTLStreamNodeMap()
        handling_mode = PySpin.CEnumerationPtr(s_nodemap.GetNode("StreamBufferHandlingMode"))
        if PySpin.IsAvailable(handling_mode) and PySpin.IsWritable(handling_mode):
            newest = handling_mode.GetEntryByName("NewestOnly")
            if PySpin.IsAvailable(newest) and PySpin.IsReadable(newest):
                handling_mode.SetIntValue(newest.GetValue())

        nodemap = self._cam.GetNodeMap()
        # Continuous acquisition
        acq_mode = PySpin.CEnumerationPtr(nodemap.GetNode("AcquisitionMode"))
        if PySpin.IsAvailable(acq_mode) and PySpin.IsWritable(acq_mode):
            cont = acq_mode.GetEntryByName("Continuous")
            if PySpin.IsAvailable(cont) and PySpin.IsReadable(cont):
                acq_mode.SetIntValue(cont.GetValue())

        # Mono8 pixel format
        pix_fmt = PySpin.CEnumerationPtr(nodemap.GetNode("PixelFormat"))
        if PySpin.IsAvailable(pix_fmt) and PySpin.IsWritable(pix_fmt):
            mono8 = pix_fmt.GetEntryByName("Mono8")
            if PySpin.IsAvailable(mono8) and PySpin.IsReadable(mono8):
                pix_fmt.SetIntValue(mono8.GetValue())

        if self.exposure_us is not None:
            self._set_manual_float(nodemap, "ExposureAuto", "ExposureTime", self.exposure_us)
        if self.gain_db is not None:
            self._set_manual_float(nodemap, "GainAuto", "Gain", self.gain_db)
        if self.fps is not None:
            en = PySpin.CBooleanPtr(nodemap.GetNode("AcquisitionFrameRateEnable"))
            if PySpin.IsAvailable(en) and PySpin.IsWritable(en):
                en.SetValue(True)
            fr = PySpin.CFloatPtr(nodemap.GetNode("AcquisitionFrameRate"))
            if PySpin.IsAvailable(fr) and PySpin.IsWritable(fr):
                fr.SetValue(min(max(self.fps, fr.GetMin()), fr.GetMax()))

        self._cam.BeginAcquisition()
        self._index = 0
        self._t0 = time.perf_counter()

    def _set_manual_float(self, nodemap, auto_name: str, val_name: str, value: float) -> None:
        PySpin = self._pyspin
        auto_node = PySpin.CEnumerationPtr(nodemap.GetNode(auto_name))
        if PySpin.IsAvailable(auto_node) and PySpin.IsWritable(auto_node):
            off = auto_node.GetEntryByName("Off")
            if PySpin.IsAvailable(off) and PySpin.IsReadable(off):
                auto_node.SetIntValue(off.GetValue())
        fnode = PySpin.CFloatPtr(nodemap.GetNode(val_name))
        if PySpin.IsAvailable(fnode) and PySpin.IsWritable(fnode):
            fnode.SetValue(min(max(value, fnode.GetMin()), fnode.GetMax()))

    def read(self) -> Optional[Frame]:
        if self._cam is None:
            return None
        img_result = self._cam.GetNextImage(self.timeout_ms)
        try:
            if img_result.IsIncomplete():
                return None
            # Copy array out before releasing the Spinnaker buffer
            arr = img_result.GetNDArray().copy()
            idx = self._index
            self._index += 1
            return Frame(
                index=idx,
                timestamp_s=time.perf_counter() - self._t0,
                image=arr,
                source_name="spinnaker",
            )
        finally:
            img_result.Release()

    def close(self) -> None:
        if self._cam is not None:
            try:
                if self._cam.IsStreaming():
                    self._cam.EndAcquisition()
                self._cam.DeInit()
            except Exception:
                pass
            del self._cam
            self._cam = None
        if self._cam_list is not None:
            self._cam_list.Clear()
            self._cam_list = None
        if self._system is not None:
            self._system.ReleaseInstance()
            self._system = None
