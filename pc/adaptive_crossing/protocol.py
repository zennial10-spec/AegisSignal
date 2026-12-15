"""Newline-delimited JSON protocol shared by the ESP32 firmware and the PC.

One protocol, two transports: it runs over UART0 (USB-TTL) and over HTTP. The PC
therefore needs no transport-specific logic, and the firmware has a single encoder.

Direction of truth: the firmware owns phase timing and is the only component that
may change a signal. The PC may only *ask*, and every ask is clamped on the MCU.
See docs/safety.md for why that split is load-bearing.

Frame format, both directions::

    {"t": "<type>", ...}\\n

Types from firmware: ``hello``, ``state``, ``ack``, ``log``
Types from PC:       ``ping``, ``extend``
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Iterable

PROTO_VERSION = 1

#: Signal phases, in cycle order. Fixed-time cycles run through all five.
PHASES = ("VEH_GREEN", "VEH_YELLOW", "ALL_RED", "PED_GREEN", "PED_CLEARANCE")

#: Phases in which an extension request may be honoured.
PEDESTRIAN_PHASES = ("PED_GREEN", "PED_CLEARANCE")


def _monotonic() -> float:
    return time.monotonic()


# --------------------------------------------------------------------------- #
# Firmware -> PC
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Limits:
    """Hard caps enforced by the firmware. The PC mirrors them for dry runs."""

    max_grants: int = 2
    want_ms_cap: int = 7000
    min_close_ms: int = 1500


@dataclass(frozen=True)
class Hello:
    """Sent once at boot and after every reconnect; carries the firmware's caps."""

    fw: str
    limits: Limits
    proto: int = PROTO_VERSION
    received_at: float = field(default_factory=_monotonic, compare=False)

    def encode(self) -> dict:
        return {
            "t": "hello",
            "fw": self.fw,
            "proto": self.proto,
            "limits": {
                "max_grants": self.limits.max_grants,
                "want_ms_cap": self.limits.want_ms_cap,
                "min_close_ms": self.limits.min_close_ms,
            },
        }


@dataclass(frozen=True)
class PhaseState:
    """Snapshot of the signal controller, emitted at ~20 Hz."""

    seq: int
    cycle: int
    phase: str
    phase_ms: int
    elapsed_ms: int
    end_in_ms: int
    ext_ms: int
    grants: int
    pc_link: bool
    received_at: float = field(default_factory=_monotonic, compare=False)

    @property
    def end_in_s(self) -> float:
        """Seconds left in this phase, as reported by the MCU at send time."""
        return self.end_in_ms / 1000.0

    @property
    def is_pedestrian_phase(self) -> bool:
        return self.phase in PEDESTRIAN_PHASES

    def encode(self) -> dict:
        return {
            "t": "state",
            "seq": self.seq,
            "cycle": self.cycle,
            "phase": self.phase,
            "phase_ms": self.phase_ms,
            "elapsed_ms": self.elapsed_ms,
            "end_in_ms": self.end_in_ms,
            "ext_ms": self.ext_ms,
            "grants": self.grants,
            "pc_link": self.pc_link,
        }


@dataclass(frozen=True)
class Ack:
    """Firmware's answer to one extension request, echoed by request id.

    ``ok`` being False is a normal, healthy outcome: the request arrived too late,
    exceeded a cap, or referred to a stale cycle. The PC logs it as a rejected ask
    rather than retrying, because a rejected ask means the phase is already gone.
    """

    id: str
    ok: bool
    granted_ms: int
    end_in_ms: int
    reason: str
    received_at: float = field(default_factory=_monotonic, compare=False)

    def encode(self) -> dict:
        return {
            "t": "ack",
            "id": self.id,
            "ok": self.ok,
            "granted_ms": self.granted_ms,
            "end_in_ms": self.end_in_ms,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LogLine:
    level: str
    msg: str
    received_at: float = field(default_factory=_monotonic, compare=False)

    def encode(self) -> dict:
        return {"t": "log", "level": self.level, "msg": self.msg}


FirmwareMessage = Hello | PhaseState | Ack | LogLine


# --------------------------------------------------------------------------- #
# PC -> firmware
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Ping:
    """Heartbeat. Silence for ``timeout`` flips ``pc_link`` false on the MCU."""

    id: str

    def encode(self) -> dict:
        return {"t": "ping", "id": self.id}


@dataclass(frozen=True)
class Extend:
    """Request to push the current pedestrian phase end out by ``want_ms``."""

    id: str
    cycle: int
    want_ms: int
    reason: str = ""

    def encode(self) -> dict:
        body = {
            "t": "extend",
            "id": self.id,
            "cycle": self.cycle,
            "want_ms": self.want_ms,
        }
        if self.reason:
            body["reason"] = self.reason
        return body


PCMessage = Ping | Extend


# --------------------------------------------------------------------------- #
# Codec
# --------------------------------------------------------------------------- #


def dumps(message: Ping | Extend | dict) -> bytes:
    """Serialise a PC->firmware message as one framed line."""
    body = message.encode() if hasattr(message, "encode") else dict(message)
    return (json.dumps(body, separators=(",", ":")) + "\n").encode()


def _require(body: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in body]
    if missing:
        raise ValueError(f"message {body.get('t')!r} missing {missing}")


def decode(line: str | bytes) -> FirmwareMessage | None:
    """Parse one firmware line.

    Returns None for blank lines and for anything that is not our protocol, which
    is how boot ROM chatter and stray debug prints get ignored instead of crashing
    the reader. Genuinely malformed messages raise, because those are bugs.
    """
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        body = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(body, dict):
        return None

    kind = body.get("t")
    if kind == "state":
        _require(body, "seq", "cycle", "phase", "phase_ms", "elapsed_ms", "end_in_ms")
        if body["phase"] not in PHASES:
            raise ValueError(f"unknown phase {body['phase']!r}")
        return PhaseState(
            seq=int(body["seq"]),
            cycle=int(body["cycle"]),
            phase=str(body["phase"]),
            phase_ms=int(body["phase_ms"]),
            elapsed_ms=int(body["elapsed_ms"]),
            end_in_ms=int(body["end_in_ms"]),
            ext_ms=int(body.get("ext_ms", 0)),
            grants=int(body.get("grants", 0)),
            pc_link=bool(body.get("pc_link", False)),
        )
    if kind == "ack":
        _require(body, "id", "ok", "granted_ms", "end_in_ms")
        return Ack(
            id=str(body["id"]),
            ok=bool(body["ok"]),
            granted_ms=int(body["granted_ms"]),
            end_in_ms=int(body["end_in_ms"]),
            reason=str(body.get("reason", "")),
        )
    if kind == "hello":
        raw = body.get("limits") or {}
        return Hello(
            fw=str(body.get("fw", "unknown")),
            proto=int(body.get("proto", PROTO_VERSION)),
            limits=Limits(
                max_grants=int(raw.get("max_grants", 2)),
                want_ms_cap=int(raw.get("want_ms_cap", 7000)),
                min_close_ms=int(raw.get("min_close_ms", 1500)),
            ),
        )
    if kind == "log":
        return LogLine(level=str(body.get("level", "info")), msg=str(body.get("msg", "")))
    return None


def decode_all(lines: Iterable[str | bytes]) -> list[FirmwareMessage]:
    """Convenience for tests and offline replay."""
    out: list[FirmwareMessage] = []
    for line in lines:
        msg = decode(line)
        if msg is not None:
            out.append(msg)
    return out
