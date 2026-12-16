"""Offline fault-injection matrix for the PC side and the simulated firmware.

Run from the repo:

    python pc/tools/fault_check.py

Each scenario injects one fault and checks the expected safe behaviour. The
hardware clamp test (oversized request, grant cap, stale cycle, vehicle phase) is
already covered on the real board by ``pc/tools/hw_check.py``; this script repeats
the clamp logic against ``SimulatedSignal`` and adds transport/controller faults
that would be dangerous to provoke on a live demo.

Exit code 0 only if every scenario passes.
"""

from __future__ import annotations

import sys
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaptive_crossing.capture import Frame  # noqa: E402
from adaptive_crossing.config import load  # noqa: E402
from adaptive_crossing.controller import CrossingSession  # noqa: E402
from adaptive_crossing.link import (  # noqa: E402
    DryRunLink,
    HttpLink,
    LinkError,
    SimulatedSignal,
)
from adaptive_crossing.perception import PersonObservation  # noqa: E402
from adaptive_crossing.protocol import Extend, PhaseState, decode, decode_all  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _pstate(cycle: int | None = None) -> PhaseState | None:
    return None


def scenario_protocol_robustness() -> None:
    good = b'{"t":"state","seq":1,"cycle":2,"phase":"PED_GREEN","phase_ms":12000,"elapsed_ms":0,"end_in_ms":12000,"ext_ms":0,"grants":0,"pc_link":true}\n'
    messages = decode_all([b"boot rom chatter\r\n", b'{"t":"state", truncated\n', good])
    check(
        "malformed/truncated lines are ignored without losing the next valid message",
        len(messages) == 1 and isinstance(messages[0], PhaseState) and messages[0].cycle == 2,
        f"decoded {len(messages)} valid message(s)",
    )
    try:
        decode('{"t":"state","seq":1}')
        ok = False
    except ValueError as exc:
        ok = "missing" in str(exc)
    check("structurally malformed message raises ValueError for the transport to handle", ok)


def scenario_stale_cycle() -> None:
    clock = Clock()
    signal = SimulatedSignal(cycle=(("PED_GREEN", 12_000),), time_fn=clock)
    old = signal.state()
    old_cycle = old.cycle
    # Run out the phase and its cycle wrap (12 s baseline, no grant).
    clock.advance(12.2)
    new_state = signal.state()
    ack = signal.extend(Extend(id="stale", cycle=old_cycle, want_ms=3000))
    check(
        "stale-cycle request is refused",
        new_state.cycle != old_cycle and not ack.ok and "stale" in ack.reason,
        f"old cycle {old_cycle} -> cycle {new_state.cycle}: {ack.reason}",
    )


def scenario_oversized() -> None:
    clock = Clock()
    signal = SimulatedSignal(cycle=(("PED_GREEN", 12_000),), time_fn=clock)
    ack = signal.extend(Extend(id="big", cycle=1, want_ms=60_000))
    state = signal.state()
    check(
        "oversized request is clamped to the 7000 ms per-grant cap",
        ack.ok and ack.granted_ms == 7000 and state.ext_ms == 7000,
        f"requested 60000 ms -> granted {ack.granted_ms} ms",
    )


def scenario_cap() -> None:
    clock = Clock()
    signal = SimulatedSignal(cycle=(("PED_GREEN", 12_000),), time_fn=clock)
    a1 = signal.extend(Extend(id="a1", cycle=1, want_ms=7000))
    a2 = signal.extend(Extend(id="a2", cycle=1, want_ms=7000))
    a3 = signal.extend(Extend(id="a3", cycle=1, want_ms=7000))
    state = signal.state()
    check(
        "grant cap stops the third extension in one cycle",
        a1.ok and a2.ok and not a3.ok and "cap" in a3.reason and state.grants == 2 and state.ext_ms == 14_000,
        f"granted ms total {state.ext_ms}, third: {a3.reason}",
    )


def scenario_too_close() -> None:
    clock = Clock()
    signal = SimulatedSignal(cycle=(("PED_GREEN", 12_000),), time_fn=clock)
    clock.advance(10.7)
    ack = signal.extend(Extend(id="late", cycle=1, want_ms=3000))
    check(
        "request inside the last 1.5 s is refused",
        not ack.ok and "close" in ack.reason,
        f"remaining ~1.3 s: {ack.reason}",
    )


def scenario_vehicle_phase() -> None:
    clock = Clock()
    signal = SimulatedSignal(
        cycle=(("VEH_GREEN", 5_000), ("PED_GREEN", 12_000)), time_fn=clock
    )
    state = signal.state()
    ack = signal.extend(Extend(id="vehicle", cycle=state.cycle, want_ms=3000))
    check(
        "request during vehicle green is refused",
        state.phase == "VEH_GREEN" and not ack.ok and "pedestrian" in ack.reason,
        f"phase={state.phase}: {ack.reason}",
    )


def scenario_heartbeat() -> None:
    clock = Clock()
    signal = SimulatedSignal(cycle=(("PED_GREEN", 12_000),), time_fn=clock)
    signal.touch()
    alive = signal.state().pc_link
    clock.advance(2.0)
    lost = signal.state().pc_link
    signal.touch()
    recovered = signal.state().pc_link
    check(
        "PC heartbeat timeout flips pc_link off and recovers on contact",
        alive and not lost and recovered,
        f"alive={alive}, after 2 s silence={lost}, after touch={recovered}",
    )


class StubSource:
    name = "stub"

    def __init__(self, frames: int) -> None:
        self.left = frames

    def read(self):
        if self.left <= 0:
            return None
        self.left -= 1
        return Frame(1, np.zeros((480, 640, 3), dtype=np.uint8), 0.0)

    def close(self) -> None:
        pass


class StubPerception:
    def process(self, image):
        return [
            PersonObservation(
                track_id=1,
                foot_xy=(320.0, 468.0),
                confidence=0.9,
                bbox=(300.0, 380.0, 340.0, 468.0),
            )
        ]


def _ped_signal() -> SimulatedSignal:
    return SimulatedSignal(cycle=(("PED_GREEN", 7000),))


def scenario_link_drop_fallback() -> None:
    class DeadLink(DryRunLink):
        def poll(self):
            raise LinkError("WiFi dropped")

        def send(self, message):
            raise LinkError("WiFi dropped")

    cfg = load()
    session = CrossingSession(cfg, DeadLink(_ped_signal()), StubSource(6), StubPerception())
    try:
        stats = session.run()
        check(
            "link dead for whole session: session survives on fixed timing, no requests",
            stats.frames == 6 and stats.requests == 0,
            f"frames={stats.frames}, requests={stats.requests}",
        )
    except Exception as exc:  # noqa: BLE001
        check("link dead for whole session: session survives on fixed timing, no requests", False, repr(exc))


def scenario_http_timeout() -> None:
    real = urllib.request.urlopen

    def boom(*args, **kwargs):
        raise TimeoutError("timed out")

    urllib.request.urlopen = boom  # type: ignore[assignment]
    try:
        link = HttpLink("http://192.0.2.1:81", timeout_s=0.1)
        try:
            link.poll()
            ok = False
        except LinkError as exc:
            ok = "timed out" in str(exc)
        try:
            link.send(Extend(id="x:0", cycle=1, want_ms=1000))
            post_ok = False
        except LinkError:
            post_ok = True
        check(
            "HTTP socket timeout becomes LinkError for GET and POST",
            ok and post_ok,
            f"GET ok={ok}, POST ok={post_ok}",
        )
    finally:
        urllib.request.urlopen = real  # type: ignore[assignment]


def scenario_ack_loss() -> None:
    class AckDroppingLink(DryRunLink):
        def __init__(self, signal):
            super().__init__(signal)
            self.dropped = False
            self.extend_messages = 0

        def send(self, message):
            if isinstance(message, Extend):
                self.extend_messages += 1
                self._acks.append(self.signal.extend(message))
                if not self.dropped:
                    self.dropped = True
                    self._acks.clear()  # swallow the ack once
                return
            super().send(message)

    link = AckDroppingLink(_ped_signal())
    cfg = load()
    session = CrossingSession(cfg, link, StubSource(8), StubPerception())
    stats = session.run()
    # State.grants advances, so the controller recovers the outcome without resending.
    check(
        "lost ack recovered from state.grants without a second grant/request",
        stats.requests == 1 and stats.granted == 1 and link.extend_messages == 1,
        f"requests={stats.requests}, granted={stats.granted}, extends sent={link.extend_messages}",
    )


def scenario_camera_drop() -> None:
    import adaptive_crossing.controller as controller_module
    from adaptive_crossing.capture import Frame as CaptureFrame, FrameSource

    class DroppingSource(FrameSource):
        name = "esp32"

        def __init__(self, frames: int) -> None:
            self.left = frames

        def read(self):
            if self.left <= 0:
                return None
            self.left -= 1
            return CaptureFrame(1, np.zeros((480, 640, 3), dtype=np.uint8), 0.0)

        def close(self) -> None:
            pass

    replacement = DroppingSource(2)
    replacement.name = "stub"
    real_open = controller_module.open_source
    controller_module.open_source = lambda camera: replacement  # type: ignore[assignment]
    try:
        cfg = load()
        cfg = replace(cfg, camera=replace(cfg.camera, source="esp32", reconnect_s=0.05))
        session = CrossingSession(cfg, DryRunLink(_ped_signal()), DroppingSource(2), StubPerception())
        stats = session.run()
        check(
            "camera stream drop reconnects and continues the session",
            stats.frames == 4,
            f"frames after reconnect={stats.frames}",
        )
    except Exception as exc:  # noqa: BLE001
        check("camera stream drop reconnects and continues the session", False, repr(exc))
    finally:
        controller_module.open_source = real_open  # type: ignore[assignment]


def scenario_no_state_no_request() -> None:
    class SilentLink(DryRunLink):
        def poll(self):
            return []  # never reports a phase

    cfg = load()
    session = CrossingSession(cfg, SilentLink(_ped_signal()), StubSource(4), StubPerception())
    stats = session.run()
    check(
        "no firmware state -> no speculative request",
        stats.frames == 4 and stats.requests == 0,
        f"requests={stats.requests}",
    )


SCENARIOS = [
    scenario_protocol_robustness,
    scenario_stale_cycle,
    scenario_oversized,
    scenario_cap,
    scenario_too_close,
    scenario_vehicle_phase,
    scenario_heartbeat,
    scenario_link_drop_fallback,
    scenario_http_timeout,
    scenario_ack_loss,
    scenario_camera_drop,
    scenario_no_state_no_request,
]


def main() -> int:
    for scenario in SCENARIOS:
        scenario()
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    failed = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} fault-injection checks passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
