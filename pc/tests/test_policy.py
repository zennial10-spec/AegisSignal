"""Decision-policy tests over synthetic pedestrians.

No video needed: the policy is a pure function of (phase state, pedestrians). These
tests are the cheapest possible proof that the rule fires when it should and stays
quiet when it should not, which is exactly the claim the project makes.
"""

from __future__ import annotations

import pytest

from adaptive_crossing.policy import (
    Pedestrian,
    PolicyConfig,
    decide,
    effective_speed,
    required_seconds,
)
from adaptive_crossing.protocol import PhaseState


def state(
    phase: str = "PED_GREEN",
    end_in_ms: int = 6000,
    pc_link: bool = True,
    cycle: int = 7,
    grants: int = 0,
) -> PhaseState:
    return PhaseState(
        seq=1,
        cycle=cycle,
        phase=phase,
        phase_ms=12000,
        elapsed_ms=6000,
        end_in_ms=end_in_ms,
        ext_ms=0,
        grants=grants,
        pc_link=pc_link,
    )


def ped(track_id: int = 1, forward_m: float = 4.5, speed: float | None = 0.5) -> Pedestrian:
    return Pedestrian(track_id=track_id, forward_m=forward_m, speed_mps=speed)


CFG = PolicyConfig()


def test_slow_pedestrian_triggers_extension():
    # 4.5 m left at the 0.6 m/s floor = 7.5 s + 1 s reaction, against 6 s of phase.
    decision = decide(state(), [ped()], CFG)
    assert decision.request
    assert decision.want_ms == 7000
    assert decision.at_risk == (1,)
    assert "needs" in decision.reason


def test_fast_pedestrian_does_not_trigger():
    # 4.5 m at 2 m/s = 2.25 s + 1 s, comfortably inside 6 s.
    decision = decide(state(), [ped(speed=2.0)], CFG)
    assert not decision.request
    assert "remaining" in decision.reason


def test_slowest_pedestrian_wins_and_is_named_first():
    peds = [ped(1, 2.0, 2.0), ped(2, 4.8, 0.6), ped(3, 3.0, 1.0)]
    decision = decide(state(), peds, CFG)
    assert decision.request
    assert decision.at_risk[0] == 2
    assert decision.worst_required_s == pytest.approx(required_seconds(peds[1], CFG))


def test_unknown_speed_is_treated_as_slow():
    # A track acquired moments ago must not be assumed sprightly.
    decision = decide(state(), [ped(speed=None)], CFG)
    assert decision.request
    assert effective_speed(ped(speed=None), CFG) == CFG.walk_speed_floor_mps


def test_no_pedestrians_no_request():
    assert not decide(state(), [], CFG).request


def test_pedestrians_already_clear_are_ignored():
    assert not decide(state(), [ped(forward_m=0.0)], CFG).request


def test_request_denied_outside_pedestrian_phases():
    decision = decide(state(phase="VEH_GREEN"), [ped()], CFG)
    assert not decision.request
    assert "not a pedestrian phase" in decision.reason


def test_request_denied_without_pc_link():
    decision = decide(state(pc_link=False), [ped()], CFG)
    assert not decision.request
    assert "fixed timing" in decision.reason


def test_request_denied_when_too_late():
    decision = decide(state(end_in_ms=1000), [ped()], CFG)
    assert not decision.request
    assert "too late" in decision.reason


def test_already_asked_track_is_not_asked_twice():
    decision = decide(state(), [ped(7)], CFG, already_requested=frozenset({7}))
    assert not decision.request


def test_second_pedestrian_still_counted_after_first_was_asked():
    peds = [ped(1, 4.8, 0.6), ped(2, 4.6, 0.6)]
    decision = decide(state(), peds, CFG, already_requested=frozenset({1}))
    assert decision.request
    assert decision.at_risk == (2,)


def test_speed_floor_overrides_measured_crawl():
    # Someone measured at 0.2 m/s is planned at 0.6 m/s, not at 0.2 m/s: we are
    # estimating a walk, not integrating a stall.
    assert effective_speed(ped(speed=0.2), CFG) == CFG.walk_speed_floor_mps


def test_latency_budget_can_flip_the_decision():
    # (4.4 - 0.5) m of walking at 0.8 m/s + 1 s reaction = 5.875 s required.
    # With 6.2 s of phase left that is comfortable, and a zero-latency pipeline
    # correctly stays quiet...
    tight = PolicyConfig(latency_budget_s=0.0)
    assert not decide(state(end_in_ms=6200), [ped(forward_m=4.4, speed=0.8)], tight).request
    # ...but 0.6 s of capture/inference/round-trip eats the margin, so the ask is
    # justified. This is why the budget is part of the rule and not an afterthought.
    assert decide(state(end_in_ms=6200), [ped(forward_m=4.4, speed=0.8)], CFG).request


def test_extension_size_is_configurable():
    cfg = PolicyConfig(want_ms=4000)
    assert decide(state(), [ped()], cfg).want_ms == 4000
