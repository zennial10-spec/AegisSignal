"""Typed configuration loaded from a single YAML file.

One file describes the whole rig — camera source, transport, calibration, policy
thresholds — so a report can quote the exact settings a run used, and so nothing
important is hidden in a default argument somewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .policy import PolicyConfig
from .safety import SafetyConfig
from .vlm import VlmConfig
from .zone import CrosswalkZone, GroundPlane

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


@dataclass(frozen=True)
class CameraConfig:
    #: webcam | esp32 | file
    source: str = "webcam"
    index: int = 0
    esp32_url: str = "http://192.168.4.1/stream"
    file: str | None = None
    width: int = 640
    height: int = 480
    #: Delay before reopening a dropped ESP32 MJPEG stream (seconds).
    reconnect_s: float = 1.0


@dataclass(frozen=True)
class LinkConfig:
    #: serial | http | dry_run
    transport: str = "serial"
    serial_port: str = "COM3"
    baud: int = 115200
    esp32_base_url: str = "http://192.168.4.1"
    #: Seconds of silence before we consider the firmware link dead.
    timeout_s: float = 1.5
    ping_interval_s: float = 0.5
    #: Wait this long for an ack before deciding it was lost and asking to retry.
    ack_timeout_s: float = 0.8
    #: Total send attempts for one request id (safe: checked against state.grants).
    max_request_attempts: int = 2


@dataclass(frozen=True)
class PerceptionConfig:
    model: str = "yolov8n-pose.pt"
    conf: float = 0.35
    tracker: str = "bytetrack.yaml"
    #: auto | cpu | cuda:0
    device: str = "auto"
    imgsz: int = 640
    #: Optional fine-tuned detection model with classes cane/crutch/wheelchair/walker.
    aid_model: str | None = None
    aid_conf: float = 0.35
    #: Person confidence at night (lower = more recall, more false positives).
    night_conf: float = 0.25
    #: Optional COCO vehicle detector for road-safety monitoring (null disables).
    vehicle_model: str | None = "yolov8n.pt"
    vehicle_conf: float = 0.35
    #: Run vehicle inference every Nth frame; cached boxes fill the others. Saves
    #: the second model's cost without stalling the pedestrian pose path.
    vehicle_every_n_frames: int = 2


@dataclass(frozen=True)
class CalibrationConfig:
    #: Foot-point polygon of the painted crosswalk, image pixels.
    crosswalk_polygon: list[list[float]] = field(
        default_factory=lambda: [[120, 300], [520, 300], [560, 470], [80, 470]]
    )
    #: Four image points and the tape-measured ground metres they correspond to.
    image_corners: list[list[float]] = field(
        default_factory=lambda: [[80, 470], [560, 470], [520, 300], [120, 300]]
    )
    ground_corners: list[list[float]] = field(
        default_factory=lambda: [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]
    )
    crossing_length_m: float = 4.0

    def zone(self) -> CrosswalkZone:
        plane = GroundPlane.from_corners(
            self.image_corners, self.ground_corners, self.crossing_length_m
        )
        return CrosswalkZone(polygon_px=_as_array(self.crosswalk_polygon), ground=plane)


@dataclass(frozen=True)
class LoggingConfig:
    dir: str = "runs"


@dataclass(frozen=True)
class DashboardConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass(frozen=True)
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    link: LinkConfig = field(default_factory=LinkConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    vlm: VlmConfig = field(default_factory=VlmConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)

    def zone(self) -> CrosswalkZone:
        return self.calibration.zone()


def _as_array(points: list[list[float]]):
    import numpy as np

    return np.array(points, dtype=float)


def _section(cls, raw: dict, **overrides):
    """Build a frozen dataclass from a YAML section, ignoring unknown keys."""
    fields = {f for f in cls.__dataclass_fields__}
    kwargs = {k: v for k, v in (raw or {}).items() if k in fields}
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return cls(**kwargs)


def load(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    policy_raw = raw.get("policy") or {}
    cfg = Config(
        camera=_section(CameraConfig, raw.get("camera")),
        link=_section(LinkConfig, raw.get("link")),
        perception=_section(PerceptionConfig, raw.get("perception")),
        calibration=_section(CalibrationConfig, raw.get("calibration")),
        policy=_section(PolicyConfig, policy_raw),
        safety=_section(SafetyConfig, raw.get("safety")),
        vlm=_section(VlmConfig, raw.get("vlm")),
        logging=_section(LoggingConfig, raw.get("logging")),
        dashboard=_section(DashboardConfig, raw.get("dashboard")),
    )
    return cfg
