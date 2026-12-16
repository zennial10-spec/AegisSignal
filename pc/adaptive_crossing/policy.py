"""The extension decision: is this pedestrian going to need more time?

Deliberately a small, deterministic, inspectable rule rather than a learned
classifier. The whole claim of the project is "we add time when someone needs it
and not otherwise", which is a claim the rule has to be auditable against.

The estimate for one pedestrian is::

    required = distance_still_to_walk / walking_speed + reaction_margin

with walking speed floored at the accessibility value (0.6 m/s), never at the
signed-design value (1.2 m/s). A pedestrian observed moving slower than the floor
is treated as at least that slow; a pedestrian observed standing still is treated
as a pedestrian who has not started walking yet, not as one who will take forever.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .protocol import PEDESTRIAN_PHASES, PhaseState


@dataclass(frozen=True)
class PolicyConfig:
    #: Slowest walking speed we plan for (m/s). Accessibility floor, not design speed.
    walk_speed_floor_mps: float = 0.6
    #: Allowance for a person to react to the signal before they start moving.
    reaction_s: float = 1.0
    #: Budget for capture -> inference -> request -> ack, so we never ask too late.
    latency_budget_s: float = 0.6
    #: Ask this much earlier than the raw deadline: more room for a retry and for
    #: the pedestrian to react. Can only cause earlier (not fewer) extensions.
    early_margin_s: float = 0.0
    #: Extra early-ask margin in low light / night mode (conservative; never later).
    night_extra_margin_s: float = 1.0
    #: Requests are pointless this close to the deadline; the MCU refuses them too.
    min_request_lead_s: float = 1.5
    #: Hard ceiling per grant; mirrors the firmware cap.
    want_ms: int = 7000
    #: Smallest grant worth asking for, and rounding step for dynamic requests.
    min_want_ms: int = 1000
    want_round_ms: int = 500
    #: Mirrors the firmware's per-cycle grant cap; used by counterfactual replay.
    max_grants_per_cycle: int = 2
    #: Per-class speed floors when a mobility aid is detected. Conservative over the
    #: generic floor: a cane/crutch/walker user is slower than the 0.6 m/s default.
    aid_speed_floor_mps: float = 0.45
    mobility_speed_floors_mps: dict[str, float] = field(
        default_factory=lambda: {
            "cane": 0.45,
            "crutch": 0.45,
            "walker": 0.45,
            "wheelchair": 0.5,
        }
    )
    #: A speed estimate needs a few observations before we trust it.
    min_speed_samples: int = 5
    #: Distance considered "already out of the crossing" (m).
    exit_tolerance_m: float = 0.5
    #: Co-located pedestrians are planned as a group: the slowest member sets the
    #: pace, and everyone within this lateral/forward radius is marked at risk too.
    group_radius_m: float = 1.5
    group_gap_forward_m: float = 2.0


@dataclass(frozen=True)
class Pedestrian:
    """One tracked person, already projected onto the road surface."""

    track_id: int
    #: Metres still to walk before leaving the crosswalk on the far side.
    forward_m: float
    #: Robust ground speed estimate (m/s), or None until enough samples exist.
    speed_mps: float | None
    confidence: float = 1.0
    #: Detected assistive device: cane | crutch | wheelchair | walker (or None).
    mobility_hint: str | None = None
    #: Lateral position across the crosswalk (metres), used to group companions.
    lateral_m: float = 0.0
    #: True when recent motion says the pedestrian has slowed/stopped in the road.
    hesitating: bool = False

    @property
    def is_inside(self) -> bool:
        return self.forward_m > 0.0


@dataclass(frozen=True)
class Decision:
    request: bool
    want_ms: int
    reason: str
    at_risk: tuple[int, ...] = ()
    required_s: dict[int, float] = field(default_factory=dict)

    @property
    def worst_required_s(self) -> float:
        return max(self.required_s.values(), default=0.0)


def effective_speed(ped: Pedestrian, cfg: PolicyConfig) -> float:
    """Walking speed to plan with, floored at the accessibility value.

    A pedestrian with no usable speed estimate yet (too few samples, i.e. they have
    only just been acquired) falls back to the floor. That is the conservative
    choice: it plans for a slow walker, which can only produce an unnecessary
    extension, never a missing one.
    """
    if ped.mobility_hint:
        floor = cfg.mobility_speed_floors_mps.get(ped.mobility_hint, cfg.aid_speed_floor_mps)
    else:
        floor = cfg.walk_speed_floor_mps
    if ped.hesitating or ped.speed_mps is None:
        return floor
    return max(ped.speed_mps, floor)


def required_seconds(ped: Pedestrian, cfg: PolicyConfig) -> float:
    """Time this pedestrian needs to clear the crossing from where they are now."""
    distance = max(ped.forward_m - cfg.exit_tolerance_m, 0.0)
    return distance / effective_speed(ped, cfg) + cfg.reaction_s


def _same_group(a: Pedestrian, b: Pedestrian, cfg: PolicyConfig) -> bool:
    return (
        abs(a.lateral_m - b.lateral_m) <= cfg.group_radius_m
        and abs(a.forward_m - b.forward_m) <= cfg.group_gap_forward_m
    )


def _dynamic_want_ms(needed_s: float, cfg: PolicyConfig) -> int:
    """Ask for what this pedestrian actually needs, rounded up, within the cap."""
    cap = max(cfg.want_ms, 0)
    if cap == 0:
        return 0
    step = max(cfg.want_round_ms, 1)
    wanted = int(math.ceil(max(needed_s, 0.0) * 1000.0 / step) * step)
    floor = min(cfg.min_want_ms, cap)
    return max(floor, min(wanted, cap))


def decide(
    state: PhaseState,
    pedestrians: list[Pedestrian],
    cfg: PolicyConfig,
    already_requested: frozenset[int] = frozenset(),
    night: bool = False,
) -> Decision:
    """Decide whether to ask for an extension right now.

    Pure function of (phase state, visible pedestrians, config, which tracks have
    already been asked for this cycle). Keeping it pure is what makes the dry run
    and the counterfactual replay trustworthy: the same code decides in all three.
    """
    if not state.is_pedestrian_phase:
        return Decision(False, 0, f"phase {state.phase} is not a pedestrian phase")
    if not state.pc_link:
        return Decision(False, 0, "firmware has no PC link; fixed timing")

    remaining_s = state.end_in_s
    if remaining_s <= cfg.min_request_lead_s:
        return Decision(False, 0, f"only {remaining_s:.1f}s left, too late to ask")

    inside = [ped for ped in pedestrians if ped.is_inside]
    by_id = {ped.track_id: ped for ped in inside}
    candidates = [ped for ped in inside if ped.track_id not in already_requested]
    required = {ped.track_id: required_seconds(ped, cfg) for ped in candidates}
    if not required:
        return Decision(False, 0, "no un-asked pedestrian still in the crossing")

    # The request must cover the worst-case pedestrian, including the pipeline's
    # own latency and the early-ask margin, or it is not worth making. At night
    # the margin only grows, so the ask can happen earlier, never later.
    lead_needed = (
        cfg.latency_budget_s
        + cfg.early_margin_s
        + (cfg.night_extra_margin_s if night else 0.0)
    )
    seed = {tid for tid, need in required.items() if need + lead_needed > remaining_s}
    if not seed:
        worst = max(required.items(), key=lambda kv: kv[1])
        return Decision(
            False,
            0,
            f"worst track {worst[0]} needs {worst[1]:.1f}s < {remaining_s:.1f}s remaining",
            required_s=required,
        )

    # Planning for a group: if one member needs time, co-located companions are
    # marked at risk too so the slowest member sets the pace for the group.
    at_risk_ids = set(seed)
    for tid in seed:
        anchor = by_id[tid]
        for other in inside:
            if other.track_id not in already_requested and _same_group(anchor, other, cfg):
                at_risk_ids.add(other.track_id)

    at_risk = tuple(sorted(at_risk_ids, key=lambda tid: required[tid], reverse=True))
    worst_tid = at_risk[0]
    worst_required = required[worst_tid]
    needed_s = worst_required + lead_needed - remaining_s
    want_ms = _dynamic_want_ms(needed_s, cfg)
    return Decision(
        True,
        want_ms,
        f"track {worst_tid} needs {worst_required:.1f}s, {remaining_s:.1f}s left"
        f" -> +{want_ms / 1000:.1f}s",
        at_risk=at_risk,
        required_s=required,
    )


def phases_allowing_extension() -> tuple[str, ...]:
    return PEDESTRIAN_PHASES
