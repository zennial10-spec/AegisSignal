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
    #: Requests are pointless this close to the deadline; the MCU refuses them too.
    min_request_lead_s: float = 1.5
    #: Prototype extension size, as specified.
    want_ms: int = 7000
    #: A speed estimate needs a few observations before we trust it.
    min_speed_samples: int = 5
    #: Distance considered "already out of the crossing" (m).
    exit_tolerance_m: float = 0.5


@dataclass(frozen=True)
class Pedestrian:
    """One tracked person, already projected onto the road surface."""

    track_id: int
    #: Metres still to walk before leaving the crosswalk on the far side.
    forward_m: float
    #: Robust ground speed estimate (m/s), or None until enough samples exist.
    speed_mps: float | None
    confidence: float = 1.0
    #: Reserved for later assistive-device classes (cane, crutch, wheelchair).
    mobility_hint: str | None = None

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
    if ped.speed_mps is None:
        return cfg.walk_speed_floor_mps
    return max(ped.speed_mps, cfg.walk_speed_floor_mps)


def required_seconds(ped: Pedestrian, cfg: PolicyConfig) -> float:
    """Time this pedestrian needs to clear the crossing from where they are now."""
    distance = max(ped.forward_m - cfg.exit_tolerance_m, 0.0)
    return distance / effective_speed(ped, cfg) + cfg.reaction_s


def decide(
    state: PhaseState,
    pedestrians: list[Pedestrian],
    cfg: PolicyConfig,
    already_requested: frozenset[int] = frozenset(),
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

    required = {
        ped.track_id: required_seconds(ped, cfg)
        for ped in pedestrians
        if ped.is_inside and ped.track_id not in already_requested
    }
    if not required:
        return Decision(False, 0, "no un-asked pedestrian still in the crossing")

    # The request must cover the worst-case pedestrian, including the pipeline's
    # own latency, or it is not worth making.
    at_risk = tuple(
        sorted(
            (tid for tid, need in required.items() if need + cfg.latency_budget_s > remaining_s),
            key=lambda tid: required[tid],
            reverse=True,
        )
    )
    if not at_risk:
        worst = max(required.items(), key=lambda kv: kv[1])
        return Decision(
            False,
            0,
            f"worst track {worst[0]} needs {worst[1]:.1f}s < {remaining_s:.1f}s remaining",
            required_s=required,
        )

    worst_tid = at_risk[0]
    want_ms = cfg.want_ms
    return Decision(
        True,
        want_ms,
        f"track {worst_tid} needs {required[worst_tid]:.1f}s, {remaining_s:.1f}s left",
        at_risk=at_risk,
        required_s=required,
    )


def phases_allowing_extension() -> tuple[str, ...]:
    return PEDESTRIAN_PHASES
