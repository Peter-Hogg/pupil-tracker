"""Closed-loop trigger logic and hardware output backends."""

from .outputs import MockTrigger, NIDAQTrigger, SerialTTLTrigger, TriggerOutput
from .state_machine import TriggerConfig, TriggerStateMachine

__all__ = [
    "TriggerConfig",
    "TriggerStateMachine",
    "TriggerOutput",
    "MockTrigger",
    "SerialTTLTrigger",
    "NIDAQTrigger",
]
