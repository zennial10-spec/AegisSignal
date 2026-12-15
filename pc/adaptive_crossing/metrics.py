"""Turning a session log into the numbers the report needs.

Three headline metrics, defined so they cannot be argued with after the fact:

**Detection quality** — fraction of processed frames with at least one person
detected while somebody was in the crossing, plus the observation count. This is a
continuity proxy; the labelled-clip tooling gives the strict precision/recall figure.

**Response time** — seconds from the decision being taken to the firmware's ack, and
separately the lead time from first sighting of that pedestrian to the request. Split
that way, a slow model does not get blamed on a slow controller.

**Unnecessary extension** — an extension was granted, but no pedestrian was still in
the crossing at the moment the *original* deadline would have expired. That is a fact
about the recorded run, not about the policy's own opinion of itself, so it is not
circular.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .events import read_events


@dataclass(frozen=True)
class ExtensionOutcome:
    request_id: str
    cycle: int
    phase: str
    remaining_s: float
    granted_ms: int
    response_s: float | None
    track_age_s: float
    still_crossing_at_original_deadline: bool

    @property
    def unnecessary(self) -> bool:
        return not self.still_crossing_at_original_deadline


def _tracks_at(track_events: list[dict], when: float, window_s: float) -> list[dict]:
    """All pedestrian snapshots within ``window_s`` of ``when``."""
    recent: list[dict] = []
    for event in track_events:
        if abs(event["ts"] - when) <= window_s:
            recent.extend(event.get("in_zone") or [])
    return recent


def outcomes(
    events: list[dict],
    exit_tolerance_m: float = 0.5,
    window_s: float = 0.75,
) -> list[ExtensionOutcome]:
    """One record per extension actually granted."""
    track_events = [e for e in events if e.get("t") == "tracks"]
    acks = {e["id"]: e for e in events if e.get("t") == "ack"}

    results: list[ExtensionOutcome] = []
    for decision in (e for e in events if e.get("t") == "decision"):
        ack = acks.get(decision.get("id"))
        if not ack or not ack.get("ok"):
            continue

        # Where the pedestrian was when the original phase would have expired.
        original_deadline = decision["ts"] + float(decision["remaining_s"])
        still_there = any(
            track.get("fwd_m", 0.0) > exit_tolerance_m
            for track in _tracks_at(track_events, original_deadline, window_s)
        )
        results.append(
            ExtensionOutcome(
                request_id=str(decision.get("id")),
                cycle=int(decision.get("cycle", 0)),
                phase=str(decision.get("phase", "")),
                remaining_s=float(decision.get("remaining_s", 0.0)),
                granted_ms=int(ack.get("granted_ms", 0)),
                response_s=float(ack["ts"]) - float(decision["ts"]),
                track_age_s=float(decision.get("track_age_s", 0.0)),
                still_crossing_at_original_deadline=still_there,
            )
        )
    return results


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def evaluate(
    path_or_events: str | list[dict],
    exit_tolerance_m: float = 0.5,
    window_s: float = 0.75,
) -> dict:
    """Full summary for one run. Accepts a log path or already-loaded events."""
    if isinstance(path_or_events, (str, Path)):
        events = read_events(path_or_events)
    else:
        events = path_or_events
    run = next((e for e in events if e.get("t") == "run"), {})
    end = next((e for e in reversed(events) if e.get("t") == "end"), {})

    outcomes_list = outcomes(events, exit_tolerance_m, window_s)
    granted = len(outcomes_list)
    unnecessary = sum(1 for o in outcomes_list if o.unnecessary)
    responses = [o.response_s for o in outcomes_list if o.response_s is not None]

    decisions = [e for e in events if e.get("t") == "decision"]
    dry_run_requests = sum(1 for d in decisions if d.get("dry_run"))
    rejected = sum(1 for e in events if e.get("t") == "ack" and not e.get("ok"))

    frames = int(end.get("frames", 0))
    frames_with_people = int(end.get("frames_with_people", 0))

    return {
        "log": None if isinstance(path_or_events, list) else str(path_or_events),
        "camera": run.get("camera"),
        "transport": run.get("transport"),
        "dry_run": run.get("dry_run"),
        "frames": frames,
        "frames_with_people": frames_with_people,
        "detection_coverage": None
        if not frames
        else round(frames_with_people / frames, 4),
        "observations": int(end.get("observations", 0)),
        "requests": len(decisions),
        "dry_run_requests": dry_run_requests,
        "granted": granted,
        "rejected": rejected,
        "extensions_ms": sum(o.granted_ms for o in outcomes_list),
        "unnecessary": unnecessary,
        "unnecessary_rate": None if not granted else round(unnecessary / granted, 4),
        "mean_response_s": _mean(responses),
        "max_response_s": round(max(responses), 4) if responses else None,
        "mean_lead_time_s": _mean([o.track_age_s for o in outcomes_list]),
        "mean_decision_latency_s": end.get("mean_decision_latency_s"),
        "outcomes": [o.__dict__ for o in outcomes_list],
    }


def format_summary(summary: dict) -> str:
    """Human-readable block for the CLI and for pasting into a lab notebook."""

    def show(value, unit: str = "") -> str:
        if value is None:
            return "n/a"
        return f"{value}{unit}"

    lines = [
        f"run        {summary.get('log') or '(in memory)'}",
        f"camera     {summary.get('camera')}   transport {summary.get('transport')}"
        f"   dry_run={summary.get('dry_run')}",
        f"frames     {summary['frames']}  with people {summary['frames_with_people']}"
        f"  coverage {show(summary['detection_coverage'])}",
        f"requests   {summary['requests']}  granted {summary['granted']}"
        f"  rejected {summary['rejected']}  added {summary['extensions_ms']} ms",
        f"response   mean {show(summary['mean_response_s'], ' s')}"
        f"  max {show(summary['max_response_s'], ' s')}",
        f"lead time  mean {show(summary['mean_lead_time_s'], ' s')} from first sighting",
        f"unnecessary {summary['unnecessary']}/{summary['granted']}"
        f"  rate {show(summary['unnecessary_rate'])}",
    ]
    return "\n".join(lines)
