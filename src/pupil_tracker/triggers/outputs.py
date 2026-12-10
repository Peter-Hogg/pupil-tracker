"""Hardware and mock trigger output backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class TriggerOutput(ABC):
    """Interface for delivering experimental trigger pulses (TTL / software)."""

    def open(self) -> None:
        """Open hardware connection if needed."""

    @abstractmethod
    def fire(self, frame_index: int, timestamp_s: float) -> None:
        """Emit a single trigger pulse."""

    def close(self) -> None:
        """Release hardware resources."""


class MockTrigger(TriggerOutput):
    """In-memory trigger logger for offline demos and unit tests."""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.events: list[tuple[int, float]] = []

    def fire(self, frame_index: int, timestamp_s: float) -> None:
        self.events.append((frame_index, timestamp_s))
        if self.verbose:
            print(f"[TRIGGER] frame={frame_index} t={timestamp_s:.3f}s")


class SerialTTLTrigger(TriggerOutput):
    """Sends a 1-byte trigger command over USB Serial to an Arduino/Teensy/Pico TTL generator.

    Cross-platform: works with `COM3` on Windows and `/dev/ttyACM0` on Linux.
    """

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        command: bytes = b"T",
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.command = command
        self._ser = None

    def open(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "pyserial is not installed. Run `pip install pyserial` to use SerialTTLTrigger."
            ) from exc
        self._ser = serial.Serial(self.port, baudrate=self.baudrate, timeout=0.05)

    def fire(self, frame_index: int, timestamp_s: float) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.write(self.command)

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None


class NIDAQTrigger(TriggerOutput):
    """Emits a digital output pulse on a National Instruments DAQ line (Windows / NI-DAQmx)."""

    def __init__(self, channel: str = "Dev1/port0/line0", pulse_ms: float = 5.0) -> None:
        self.channel = channel
        self.pulse_ms = pulse_ms
        self._task: Optional[object] = None

    def open(self) -> None:
        try:
            import nidaqmx  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "nidaqmx is not installed. Run `pip install nidaqmx` to use NIDAQTrigger."
            ) from exc
        task = nidaqmx.Task()
        task.do_channels.add_do_chan(self.channel)
        task.write(False)
        self._task = task

    def fire(self, frame_index: int, timestamp_s: float) -> None:
        import time

        if self._task is not None:
            self._task.write(True)  # type: ignore[attr-defined]
            time.sleep(self.pulse_ms / 1000.0)
            self._task.write(False)  # type: ignore[attr-defined]

    def close(self) -> None:
        if self._task is not None:
            self._task.close()  # type: ignore[attr-defined]
            self._task = None
