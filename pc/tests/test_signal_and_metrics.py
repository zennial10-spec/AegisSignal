"""Regression tests for the simulated signal controller and metric definitions."""

from __future__ import annotations

import pytest

from adaptive_crossing.link import DEFAULT_CYCLE, DryRunLink, SimulatedSignal
from adaptive_crossing.metrics import evaluate, outcomes
from adaptive_crossing.protocol import Extend, Limits


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_signal(clock: FakeClock, limits: Limits | None = None) -> SimulatedSignal:
    return SimulatedSignal(DEFAULT_CYCLE, limits=limits, time_fn=clock)


def advance_to_pedestrian_phase(clock: FakeClock, signal: SimulatedSignal) -> None:
    """12 s vehicle green + 3 s yellow + 2 s all-red = 17 s."""
    clock.advance(17.0)
    assert signal.state().phase == "PED_GREEN"


def test_cycle_runs_in_order():
    clock = FakeClock()
    signal = make_signal(clock)
    assert signal.state().phase == "VEH_GREEN"
    clock.advance(12.0)
    assert signal.state().phase == "VEH_YELLOW"
    clock.advance(3.0)
    assert signal.state().phase == "ALL_RED"
    clock.advance(2.0)
    assert signal.state().phase == "PED_GREEN"
    clock.advance(12.0)
    assert signal.state().phase == "PED_CLEARANCE"
    clock.advance(7.0)
    assert signal.state().phase == "VEH_GREEN"


def test_extension_pushes_the_deadline():
    clock = FakeClock()
    signal = make_signal(clock)
    advance_to_pedestrian_phase(clock, signal)
    clock.advance(8.0)
    before = signal.state()
    ack = signal.extend(Extend(id="1:0", cycle=before.cycle, want_ms=7000))
    assert ack.ok
    assert ack.granted_ms == 7000
    assert ack.end_in_ms > before.end_in_ms


def test_extension_is_clamped_to_the_firmware_cap():
    clock = FakeClock()
    signal = make_signal(clock)
    advance_to_pedestrian_phase(clock, signal)
    clock.advance(2.0)
    state = signal.state()
    ack = signal.extend(Extend(id="1:0", cycle=state.cycle, want_ms=60_000))
    assert ack.ok
    assert ack.granted_ms == 7000  # want_ms_cap, not the 60 s asked for


def test_grant_cap_is_enforced():
    clock = FakeClock()
    signal = make_signal(clock)
    advance_to_pedestrian_phase(clock, signal)
    clock.advance(1.0)
    state = signal.state()
    assert signal.extend(Extend(id="a", cycle=state.cycle, want_ms=7000)).ok
    assert signal.extend(Extend(id="b", cycle=state.cycle, want_ms=7000)).ok
    third = signal.extend(Extend(id="c", cycle=state.cycle, want_ms=7000))
    assert not third.ok
    assert third.reason == "grant cap reached"


def test_no_extension_after_the_hard_close():
    clock = FakeClock()
    signal = make_signal(clock)
    advance_to_pedestrian_phase(clock, signal)
    clock.advance(11.0)  # 1 s left in a 12 s pedestrian green
    state = signal.state()
    ack = signal.extend(Extend(id="late", cycle=state.cycle, want_ms=7000))
    assert not ack.ok
    assert ack.reason == "too close to phase end"


def test_stale_cycle_request_rejected():
    clock = FakeClock()
    signal = make_signal(clock)
    advance_to_pedestrian_phase(clock, signal)
    state = signal.state()
    ack = signal.extend(Extend(id="old", cycle=state.cycle - 1, want_ms=7000))
    assert not ack.ok
    assert ack.reason == "stale cycle"


def test_request_during_vehicle_green_rejected():
    clock = FakeClock()
    signal = make_signal(clock)
    state = signal.state()
    ack = signal.extend(Extend(id="x", cycle=state.cycle, want_ms=7000))
    assert not ack.ok
    assert ack.reason == "not a pedestrian phase"


def test_pc_link_drops_when_heartbeat_stops():
    clock = FakeClock()
    signal = make_signal(clock)
    assert signal.state().pc_link
    clock.advance(10.0)
    assert not signal.state().pc_link


def test_dry_run_link_returns_state_and_acks():
    clock = FakeClock()
    link = DryRunLink(make_signal(clock))
    link.open()
    clock.advance(17.0)
    polled = link.poll()
    assert polled and polled[-1].phase == "PED_GREEN"
    link.send(Extend(id="1:0", cycle=polled[-1].cycle, want_ms=7000))
    acks = [m for m in link.poll() if hasattr(m, "ok")]
    assert acks and acks[0].ok


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def session_events(deadline_has_pedestrian: bool) -> list[dict]:
    """One granted extension, and a pedestrian either still there or already gone."""
    events = [
        {"t": "run", "ts": 0.0, "camera": "webcam", "transport": "dry_run", "dry_run": False},
        # Decision taken 5 s before the original deadline.
        {
            "t": "decision", "ts": 100.0, "id": "1:0", "cycle": 1,
            "phase": "PED_GREEN", "remaining_s": 5.0, "want_ms": 7000,
            "at_risk": [2], "worst_track": 2, "required_s": 8.9,
            "track_age_s": 2.4, "decision_latency_s": 0.04, "dry_run": False,
        },
        {"t": "ack", "ts": 100.12, "id": "1:0", "ok": True, "granted_ms": 7000,
         "end_in_ms": 11900, "reason": "granted"},
        # Snapshots bracketing the original deadline (t = 105). Track logging runs at
        # ~3 Hz, so neighbouring samples are a third of a second apart.
        {"t": "tracks", "ts": 103.0, "in_zone": [{"id": 2, "fwd_m": 2.8, "v_mps": 0.6}]},
        {"t": "tracks", "ts": 105.2, "in_zone": [{"id": 2, "fwd_m": 1.1, "v_mps": 0.6}]
         if deadline_has_pedestrian else []},
        {"t": "end", "ts": 120.0, "frames": 200, "frames_with_people": 64,
         "observations": 300, "mean_decision_latency_s": 0.041},
    ]
    return events


def test_necessary_extension_is_counted_when_pedestrian_still_crossing():
    result = outcomes(session_events(deadline_has_pedestrian=True))
    assert len(result) == 1
    assert not result[0].unnecessary
    assert result[0].response_s == pytest.approx(0.12)


def test_unnecessary_extension_is_counted_when_pedestrian_already_clear():
    result = outcomes(session_events(deadline_has_pedestrian=False))
    assert len(result) == 1
    assert result[0].unnecessary


def test_evaluate_summarises_a_session():
    summary = evaluate(session_events(deadline_has_pedestrian=False))
    assert summary["granted"] == 1
    assert summary["unnecessary"] == 1
    assert summary["unnecessary_rate"] == 1.0
    assert summary["mean_response_s"] == pytest.approx(0.12)
    assert summary["detection_coverage"] == pytest.approx(0.32)
    assert summary["extensions_ms"] == 7000


def test_rejected_requests_are_not_counted_as_extensions():
    events = session_events(True)
    events[2]["ok"] = False
    summary = evaluate(events)
    assert summary["granted"] == 0
    assert summary["rejected"] == 1
    assert summary["unnecessary_rate"] is None


def test_evaluate_on_empty_log_is_safe():
    summary = evaluate([])
    assert summary["frames"] == 0
    assert summary["unnecessary_rate"] is None
