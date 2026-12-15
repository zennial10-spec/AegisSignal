"""Adaptive pedestrian-phase extension, PC side.

The ESP32 owns signal timing and safety; this package decides when to *ask* for
more time and measures whether the ask was justified.
"""

from .config import Config, load
from .policy import Decision, Pedestrian, PolicyConfig, decide, required_seconds
from .protocol import Ack, Extend, Hello, PhaseState, Ping, decode, dumps
from .zone import CrosswalkZone, GroundPlane, SpeedEstimator

__all__ = [
    "Ack",
    "Config",
    "CrosswalkZone",
    "Decision",
    "Extend",
    "GroundPlane",
    "Hello",
    "Pedestrian",
    "PhaseState",
    "Ping",
    "PolicyConfig",
    "SpeedEstimator",
    "decode",
    "decide",
    "dumps",
    "load",
    "required_seconds",
]

__version__ = "0.1.0"
