"""One protocol, three transports.

* ``SerialLink``  — UART0 over the USB-TTL adapter. Works with no WiFi at all.
* ``HttpLink``    — the same JSON lines over the ESP32's little web server.
* ``DryRunLink``  — a local stand-in that advances a fixed-time cycle in software.

``DryRunLink`` exists for two concrete reasons: the whole PC pipeline can be built
and demoed before the board is wired, and the controller loop can be tested without
hardware. It mirrors the firmware's clamp rules, but **the firmware is authoritative**
— in a real rig the MCU's numbers win, always.

Absolute phase deadlines live on the MCU. Nothing here is allowed to invent one.
"""

from __future__ import annotations

import http.client
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Iterable

from .protocol import Ack, Extend, Hello, Limits, PhaseState, Ping, decode, dumps


class LinkError(RuntimeError):
    """Transport is unusable. Callers treat this as 'run on fixed timing'."""


class Link(ABC):
    """Bidirectional link to the signal controller."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def send(self, message: Ping | Extend) -> None: ...

    @abstractmethod
    def poll(self) -> list: ...


# --------------------------------------------------------------------------- #
# Serial
# --------------------------------------------------------------------------- #


class SerialLink(Link):
    """Line-delimited JSON over a serial port.

    A reader thread decodes lines so the vision loop never blocks on UART. Boot ROM
    chatter and stray ``Serial.print`` output arrive on the same RX wire, so the
    decoder drops anything that is not our protocol.
    """

    def __init__(self, port: str = "COM3", baud: int = 115200) -> None:
        self.port = port
        self.baud = baud
        self._serial = None
        self._reader: threading.Thread | None = None
        self._stop = threading.Event()
        self._inbox: queue.Queue = queue.Queue()

    def open(self) -> None:
        try:
            import serial
        except ImportError as exc:  # pragma: no cover - dependency error path
            raise LinkError("pyserial is not installed") from exc
        try:
            self._serial = serial.Serial(self.port, self.baud, timeout=0.2)
        except Exception as exc:
            raise LinkError(f"cannot open {self.port}: {exc}") from exc

        self._stop.clear()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._serial.readline()
            except Exception:  # port unplugged mid-run
                break
            if not raw:
                continue
            try:
                message = decode(raw)
            except ValueError:
                continue
            if message is not None:
                self._inbox.put(message)

    def send(self, message: Ping | Extend) -> None:
        if self._serial is None:
            raise LinkError("serial link is not open")
        try:
            self._serial.write(dumps(message))
            self._serial.flush()
        except Exception as exc:
            raise LinkError(f"serial write failed: {exc}") from exc

    def poll(self) -> list:
        out = []
        while True:
            try:
                out.append(self._inbox.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        self._stop.set()
        if self._reader is not None:
            self._reader.join(timeout=1.0)
            self._reader = None
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


class HttpLink(Link):
    """Same protocol over the ESP32's HTTP server.

    ``poll`` is a GET of ``/state``; the firmware marks the PC link alive on any
    request, so polling doubles as the heartbeat. Uses urllib from the standard
    library rather than adding a client dependency for two endpoints.
    """

    def __init__(self, base_url: str = "http://192.168.4.1", timeout_s: float = 1.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._last_seq = -1
        self._pending: list = []

    def open(self) -> None:
        # Fail loudly at startup rather than mid-demo if the camera is unreachable.
        try:
            self._get("/health")
        except LinkError:
            raise
        except Exception as exc:
            raise LinkError(f"{self.base_url} unreachable: {exc}") from exc

    def _get(self, path: str) -> str:
        request = urllib.request.Request(self.base_url + path, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            # Socket timeouts and reset connections surface as TimeoutError/OSError,
            # not URLError. Every transport failure must look like LinkError so the
            # controller can fall back to fixed timing instead of dying mid-run.
            raise LinkError(f"GET {path} failed: {exc}") from exc

    def _post(self, path: str, body: dict) -> str:
        data = json.dumps(body).encode()
        request = urllib.request.Request(
            self.base_url + path, data=data, method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise LinkError(f"POST {path} failed: {exc}") from exc

    def send(self, message: Ping | Extend) -> None:
        if isinstance(message, Ping):
            return  # polling is the heartbeat on this transport
        reply = self._post("/extend", message.encode())
        for line in reply.splitlines():
            try:
                parsed = decode(line)
            except ValueError as exc:
                raise LinkError(f"malformed /extend reply: {exc}") from exc
            if parsed is not None:
                self._pending.append(parsed)

    def poll(self) -> list:
        out, self._pending = self._pending, []
        body = self._get("/state")
        for line in body.splitlines():
            try:
                parsed = decode(line)
            except ValueError as exc:
                # A protocol-broken reply is a transport failure, not a reason to
                # crash the vision loop: drop state and fall back to fixed timing.
                raise LinkError(f"malformed /state reply: {exc}") from exc
            if isinstance(parsed, PhaseState):
                # Deduplicate: the same phase snapshot may be returned twice.
                if parsed.seq != self._last_seq:
                    self._last_seq = parsed.seq
                    out.append(parsed)
            elif parsed is not None:
                out.append(parsed)
        return out

    def close(self) -> None:
        self._pending.clear()


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #

DEFAULT_CYCLE = (
    ("VEH_GREEN", 12_000),
    ("VEH_YELLOW", 3_000),
    ("ALL_RED", 2_000),
    ("PED_GREEN", 12_000),
    ("PED_CLEARANCE", 7_000),
)


class SimulatedSignal:
    """Software stand-in for the MCU: fixed-time cycle plus the same clamps.

    Kept intentionally small. It is not a second implementation of the signal
    controller, it is a fixture, and it says so out loud.
    """

    def __init__(
        self,
        cycle: Iterable[tuple[str, int]] = DEFAULT_CYCLE,
        limits: Limits | None = None,
        time_fn=time.monotonic,
        link_timeout_ms: int = 1500,
    ) -> None:
        self.cycle_steps = tuple(cycle)
        self.limits = limits or Limits()
        self.link_timeout_ms = link_timeout_ms
        self._time = time_fn
        self._started_at = self._time()
        self._phase_index = 0
        self._phase_started = self._started_at
        self._extension_ms = 0
        self._grants = 0
        self._cycle_id = 1
        self._seq = 0
        self._last_contact: float | None = self._time()

    # -- timing ---------------------------------------------------------- #

    def _advance(self) -> None:
        while True:
            _, duration = self.cycle_steps[self._phase_index]
            total_s = (duration + self._extension_ms) / 1000.0
            if (self._time() - self._phase_started) < total_s:
                return
            # Advance the start to the scheduled boundary, not to "now". Otherwise a
            # clock that jumps (slow start, paused debugger) silently shifts the whole
            # cycle and the simulator stops being a fixed-time reference.
            self._phase_started += total_s
            self._phase_index = (self._phase_index + 1) % len(self.cycle_steps)
            self._extension_ms = 0
            self._grants = 0
            if self._phase_index == 0:
                self._cycle_id += 1

    @property
    def phase(self) -> str:
        return self.cycle_steps[self._phase_index][0]

    def state(self) -> PhaseState:
        self._advance()
        self._seq += 1
        phase, duration = self.cycle_steps[self._phase_index]
        elapsed_ms = int((self._time() - self._phase_started) * 1000.0)
        total_ms = duration + self._extension_ms
        linked = (
            self._last_contact is not None
            and (self._time() - self._last_contact) * 1000.0 <= self.link_timeout_ms
        )
        return PhaseState(
            seq=self._seq,
            cycle=self._cycle_id,
            phase=phase,
            phase_ms=total_ms,
            elapsed_ms=elapsed_ms,
            end_in_ms=max(total_ms - elapsed_ms, 0),
            ext_ms=self._extension_ms,
            grants=self._grants,
            pc_link=linked,
        )

    def touch(self) -> None:
        self._last_contact = self._time()

    # -- extension ------------------------------------------------------- #

    def extend(self, message: Extend) -> Ack:
        self.touch()
        state = self.state()
        if message.cycle != state.cycle:
            return self._reject(message, state, "stale cycle")
        if state.phase not in ("PED_GREEN", "PED_CLEARANCE"):
            return self._reject(message, state, "not a pedestrian phase")
        if self._grants >= self.limits.max_grants:
            return self._reject(message, state, "grant cap reached")
        if state.end_in_ms <= self.limits.min_close_ms:
            return self._reject(message, state, "too close to phase end")

        granted = min(message.want_ms, self.limits.want_ms_cap)
        self._extension_ms += granted
        self._grants += 1
        after = self.state()
        return Ack(
            id=message.id,
            ok=True,
            granted_ms=granted,
            end_in_ms=after.end_in_ms,
            reason="granted",
        )

    def _reject(self, message: Extend, state: PhaseState, why: str) -> Ack:
        return Ack(
            id=message.id, ok=False, granted_ms=0, end_in_ms=state.end_in_ms, reason=why
        )


class DryRunLink(Link):
    """Drives a :class:`SimulatedSignal` in-process. No hardware, no network."""

    def __init__(self, signal: SimulatedSignal | None = None) -> None:
        self.signal = signal or SimulatedSignal()
        self._acks: list = []

    def open(self) -> None:
        self.signal.touch()

    def close(self) -> None:
        self._acks.clear()

    def send(self, message: Ping | Extend) -> None:
        if isinstance(message, Ping):
            self.signal.touch()
            return
        self._acks.append(self.signal.extend(message))

    def poll(self) -> list:
        out = list(self._acks)
        self._acks.clear()
        out.append(self.signal.state())
        return out


def make_link(transport: str, **kwargs) -> Link:
    """Factory used by the CLI; keeps transport choice in one place."""
    transport = transport.lower()
    if transport == "serial":
        return SerialLink(kwargs.get("port", "COM3"), kwargs.get("baud", 115200))
    if transport == "http":
        return HttpLink(kwargs.get("base_url", "http://192.168.4.1"), kwargs.get("timeout_s", 1.5))
    if transport == "dry_run":
        return DryRunLink()
    raise ValueError(f"unknown transport {transport!r}")


def hello(fw: str = "sim") -> Hello:
    """Handy default for transports that do not announce themselves."""
    return Hello(fw=fw, limits=Limits())
