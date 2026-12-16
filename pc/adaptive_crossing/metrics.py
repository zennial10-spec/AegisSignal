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

import math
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


def _nearest_percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(ordered[index], 2)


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

    safety_events = [e for e in events if e.get("t") == "safety"]
    safety_counts: dict[str, int] = {}
    for safety_event in safety_events:
        kind = str(safety_event.get("kind", "unknown"))
        safety_counts[kind] = safety_counts.get(kind, 0) + 1
    # Also count safety_error events (logged as t="safety_error")
    error_events = [e for e in events if e.get("t") == "safety_error"]
    for error_event in error_events:
        kind = str(error_event.get("kind", "unknown"))
        safety_counts[kind] = safety_counts.get(kind, 0) + 1
    end_safety = end.get("safety") if isinstance(end.get("safety"), dict) else {}
    safety_summary = dict(end_safety)
    safety_summary["counts"] = safety_counts or dict(end_safety.get("counts") or {})
    safety_summary.setdefault("max_speed_kmh", None)
    safety_summary.setdefault("night_frames", 0)
    safety_summary.setdefault("vehicle_observations", 0)

    # Traffic-calming statistics from the logged vehicle snapshots (~3 Hz), not
    # from every frame. These are camera estimates; enforcement needs calibrated
    # radar/lidar and human review.
    vehicle_speeds: list[float] = []
    vehicle_ids: set[int] = set()
    for event in events:
        if event.get("t") != "vehicles":
            continue
        for vehicle in event.get("vehicles") or []:
            if vehicle.get("id") is not None:
                vehicle_ids.add(int(vehicle["id"]))
            speed = vehicle.get("v_kmh")
            if speed is not None:
                vehicle_speeds.append(float(speed))
    safety_summary["vehicles_tracked"] = len(vehicle_ids)
    safety_summary["speed_samples"] = len(vehicle_speeds)
    safety_summary["mean_speed_kmh"] = _mean(vehicle_speeds)
    safety_summary["p95_speed_kmh"] = _nearest_percentile(vehicle_speeds, 0.95)
    limit = run.get("speed_limit_kmh")
    tolerance = float(run.get("speed_tolerance_kmh") or 0.0)
    if limit is not None and vehicle_speeds:
        above = sum(1 for speed in vehicle_speeds if speed > float(limit) + tolerance)
        safety_summary["overspeed_sample_share"] = round(above / len(vehicle_speeds), 4)
    else:
        safety_summary["overspeed_sample_share"] = None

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
        "mean_person_inference_s": end.get("mean_person_inference_s"),
        "mean_vehicle_inference_s": end.get("mean_vehicle_inference_s"),
        "duration_s": end.get("duration_s"),
        "fps": end.get("fps"),
        "vlm": end.get("vlm") if isinstance(end.get("vlm"), dict) else {},
        "outcomes": [o.__dict__ for o in outcomes_list],
        "safety_counts": safety_counts,
        "safety_events": safety_events,
        "safety": safety_summary,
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
    safety_counts = summary.get("safety_counts") or {}
    if safety_counts or (summary.get("safety") or {}).get("events"):
        max_speed = (summary.get("safety") or {}).get("max_speed_kmh")
        counts_text = ", ".join(f"{k}={v}" for k, v in sorted(safety_counts.items())) or "none"
        lines.append(f"safety     {counts_text}  max speed {show(max_speed, ' km/h')}")
    return "\n".join(lines)
