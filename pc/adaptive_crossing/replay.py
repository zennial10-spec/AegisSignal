"""Counterfactual replay: what would other policies have done on the same tracks?

The session log already contains periodic track snapshots (every 5 frames): forward
distance, lateral position, walking speed, aid hint, hesitation and the phase/cycle
the snapshot belonged to. That is enough to run the *same deterministic policy*
offline against alternative thresholds, without a camera or a board.

For every pedestrian phase in the log we reconstruct the phase deadline (the
recorded phase start minus any extension already applied at first sight), then run
the policy's ``decide`` step on the recorded observations, applying the firmware's
clamps in software: at most ``max_grants_per_cycle`` grants, each at most
``want_ms``, refused inside the last 1.5 s, and only in pedestrian phases.

This is a study of the policy design space, not a second controller: the
authoritative timing is still the ESP32 firmware. Numbers from here go next to
the live metrics in the report, labelled as counterfactual.
"""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from statistics import mean

from .events import read_events
from .metrics import evaluate
from .policy import Pedestrian, PolicyConfig, decide
from .protocol import PEDESTRIAN_PHASES, PhaseState

#: Assistive-device class names, mirroring perception.AID_CLASSES without importing
#: the vision stack into replay.
AID_HINTS = ("cane", "crutch", "wheelchair", "walker")


def policy_from_events(events: list[dict]) -> PolicyConfig:
    """The policy config recorded in the run event, plus defaults for new fields."""
    run = next((e for e in events if e.get("t") == "run"), {})
    raw = run.get("policy") or {}
    known = {f.name for f in fields(PolicyConfig)}
    kwargs = {k: v for k, v in raw.items() if k in known}
    # YAML gives string keys for the per-class floor map; keep only known hints.
    floors = kwargs.get("mobility_speed_floors_mps")
    if isinstance(floors, dict):
        kwargs["mobility_speed_floors_mps"] = {
            str(k): float(v) for k, v in floors.items() if k in AID_HINTS
        }
    try:
        return PolicyConfig(**kwargs)
    except TypeError:
        return PolicyConfig()


def _pedestrians(snapshots: list[dict]) -> list[Pedestrian]:
    peds: list[Pedestrian] = []
    for snap in snapshots or ():
        speed = snap.get("v_mps")
        hint = snap.get("hint")
        peds.append(
            Pedestrian(
                track_id=int(snap.get("id", 0)),
                forward_m=float(snap.get("fwd_m", 0.0)),
                speed_mps=None if speed is None else float(speed),
                confidence=float(snap.get("conf", 1.0)),
                mobility_hint=hint if hint in AID_HINTS else None,
                lateral_m=float(snap.get("lateral_m", 0.0)),
                hesitating=bool(snap.get("hesitating", False)),
            )
        )
    return peds


def _segments(events: list[dict]) -> dict[tuple[int, str], dict]:
    """Nominal (unextended) deadline for each observed pedestrian phase."""
    segments: dict[tuple[int, str], dict] = {}
    for event in events:
        if event.get("t") != "phase":
            continue
        phase = event.get("phase")
        cycle = event.get("cycle")
        if phase not in PEDESTRIAN_PHASES or cycle is None:
            continue
        cycle = int(cycle)
        key = (cycle, str(phase))
        if key in segments:
            continue
        nominal_s = (
            float(event.get("end_in_ms", 0)) - float(event.get("ext_ms", 0))
        ) / 1000.0
        if nominal_s <= 0:
            continue
        segments[key] = {
            "cycle": cycle,
            "phase": str(phase),
            "log_ts": float(event["ts"]),
            "nominal_deadline": float(event["ts"]) + nominal_s,
        }
    return segments


def _present_near(
    samples: list[dict],
    when: float,
    tolerance_m: float,
    window_s: float,
) -> bool:
    """Was a pedestrian still inside the crossing with walking left near ``when``?"""
    for sample in samples:
        if abs(sample["ts"] - when) > window_s:
            continue
        for track in sample.get("in_zone") or ():
            if float(track.get("fwd_m", 0.0)) > tolerance_m:
                return True
    return False


def simulate(
    events: list[dict],
    policy: PolicyConfig | None = None,
    fixed: bool = False,
    exit_tolerance_m: float = 0.5,
    window_s: float = 0.75,
) -> dict:
    """Replay one policy over the track snapshots of a single session log."""
    cfg = policy or policy_from_events(events)
    segments = _segments(events)
    samples_by_key: dict[tuple[int, str], list[dict]] = {}
    for event in events:
        if event.get("t") != "tracks":
            continue
        phase = event.get("phase")
        cycle = event.get("cycle")
        if phase not in PEDESTRIAN_PHASES or cycle is None:
            continue
        key = (int(cycle), str(phase))
        if key not in segments:
            continue
        samples_by_key.setdefault(key, []).append(
            {"ts": float(event["ts"]), "in_zone": event.get("in_zone") or []}
        )
    for samples in samples_by_key.values():
        samples.sort(key=lambda s: s["ts"])

    requests = 0
    rejected = 0
    grants: list[dict] = []
    needed_phases = 0
    covered_phases = 0
    insufficient_phases = 0

    for key, segment in segments.items():
        samples = samples_by_key.get(key, [])
        if not samples:
            continue
        baseline = segment["nominal_deadline"]
        needed = _present_near(samples, baseline, exit_tolerance_m, window_s)
        needed_phases += int(needed)

        deadline = baseline
        grants_used = 0
        asked: set[int] = set()
        phase_grants: list[dict] = []
        for sample in samples:
            if fixed:
                break
            t = sample["ts"]
            remaining = deadline - t
            if remaining <= 0:
                continue
            peds = _pedestrians(sample["in_zone"])
            # night flag is present on track samples logged after the safety/night update
            night = any(
                track.get("night") is True
                for track in sample.get("in_zone") or ()
            )
            state = PhaseState(
                seq=0,
                cycle=segment["cycle"],
                phase=segment["phase"],
                phase_ms=int(max(baseline - segment["log_ts"], 0.0) * 1000),
                elapsed_ms=int(max(t - segment["log_ts"], 0.0) * 1000),
                end_in_ms=int(remaining * 1000),
                ext_ms=int(max(deadline - baseline, 0.0) * 1000),
                grants=grants_used,
                pc_link=True,
            )
            decision = decide(state, peds, cfg, frozenset(asked), night=night)
            if not decision.request:
                continue
            requests += 1
            asked.update(decision.at_risk)
            if grants_used >= cfg.max_grants_per_cycle:
                rejected += 1
                continue
            if remaining * 1000.0 <= 1500.0 or decision.want_ms <= 0:
                rejected += 1
                continue
            granted_ms = int(min(decision.want_ms, cfg.want_ms))
            deadline += granted_ms / 1000.0
            grants_used += 1
            grant = {
                "cycle": segment["cycle"],
                "phase": segment["phase"],
                "ts": t,
                "remaining_before_s": round(remaining, 3),
                "original_deadline": t + remaining,
                "granted_ms": granted_ms,
                "at_risk": list(decision.at_risk),
                "still_crossing_at_original_deadline": _present_near(
                    samples, t + remaining, exit_tolerance_m, window_s
                ),
            }
            grant["unnecessary"] = not grant["still_crossing_at_original_deadline"]
            grants.append(grant)
            phase_grants.append(grant)

        if phase_grants and deadline > baseline + 0.05:
            if needed:
                covered_phases += 1
            if _present_near(samples, deadline, exit_tolerance_m, window_s):
                insufficient_phases += 1

    unnecessary = sum(1 for g in grants if g["unnecessary"])
    granted = len(grants)
    added_ms = sum(g["granted_ms"] for g in grants)
    return {
        "phases_observed": len([k for k in segments if samples_by_key.get(k)]),
        "phases_needing_extension": needed_phases,
        "phases_covered": covered_phases,
        "missed_phases": needed_phases - covered_phases,
        "requests": requests,
        "granted": granted,
        "rejected": rejected,
        "extensions_ms": added_ms,
        "added_delay_s": round(added_ms / 1000.0, 3),
        "unnecessary": unnecessary,
        "unnecessary_rate": None
        if not granted
        else round(unnecessary / granted, 4),
        "still_crossing_after_extension": insufficient_phases,
        "mean_remaining_at_request_s": None
        if not grants
        else round(mean(g["remaining_before_s"] for g in grants), 3),
        "grants": grants,
    }


def sweep(
    events: list[dict],
    base: PolicyConfig | None = None,
    exit_tolerance_m: float = 0.5,
) -> list[dict]:
    """Replay a fixed set of policy variants on one log."""
    current = base or policy_from_events(events)
    variants: list[tuple[str, PolicyConfig | None, bool]] = [
        ("fixed-time baseline", None, True),
        ("current policy", current, False),
        ("speed floor 0.8 m/s", replace(current, walk_speed_floor_mps=0.8), False),
        ("speed floor 1.0 m/s", replace(current, walk_speed_floor_mps=1.0), False),
        ("design speed 1.2 m/s", replace(current, walk_speed_floor_mps=1.2), False),
        ("latency budget 0.3 s", replace(current, latency_budget_s=0.3), False),
        ("latency budget 0.9 s", replace(current, latency_budget_s=0.9), False),
        ("latency budget 1.2 s", replace(current, latency_budget_s=1.2), False),
        ("early margin 0 s", replace(current, early_margin_s=0.0), False),
        ("early margin 1.5 s", replace(current, early_margin_s=1.5), False),
        ("one grant per cycle", replace(current, max_grants_per_cycle=1), False),
        ("fixed +7 s request", replace(current, min_want_ms=current.want_ms), False),
    ]
    rows: list[dict] = []
    for name, cfg, fixed in variants:
        result = simulate(events, cfg, fixed=fixed, exit_tolerance_m=exit_tolerance_m)
        rows.append({"variant": name, "fixed": fixed, **result})
    return rows


def _aggregate(rows_by_log: list[list[dict]]) -> list[dict]:
    """Sum counts across logs variant by variant and recompute the rates."""
    names: list[str] = []
    for rows in rows_by_log:
        for row in rows:
            if row["variant"] not in names:
                names.append(row["variant"])
    out: list[dict] = []
    for name in names:
        picked = [row for rows in rows_by_log for row in rows if row["variant"] == name]
        if not picked:
            continue
        total = {
            "variant": name,
            "fixed": picked[0]["fixed"],
            "logs": len(picked),
        }
        for key in (
            "phases_observed",
            "phases_needing_extension",
            "phases_covered",
            "missed_phases",
            "requests",
            "granted",
            "rejected",
            "extensions_ms",
            "unnecessary",
            "still_crossing_after_extension",
        ):
            total[key] = sum(int(row[key]) for row in picked)
        total["added_delay_s"] = round(total["extensions_ms"] / 1000.0, 3)
        total["unnecessary_rate"] = (
            None
            if not total["granted"]
            else round(total["unnecessary"] / total["granted"], 4)
        )
        remainings = [
            row["mean_remaining_at_request_s"]
            for row in picked
            if row["mean_remaining_at_request_s"] is not None
        ]
        total["mean_remaining_at_request_s"] = (
            None if not remainings else round(mean(remainings), 3)
        )
        out.append(total)
    return out


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(logs: list[str], variants: list[dict], actual: list[dict]) -> str:
    lines = [
        "# Counterfactual policy report",
        "",
        "Replayed from recorded track snapshots. The fixed-time baseline is the",
        "reference: `missed_phases` on it is how many pedestrian phases contained",
        "someone who would still have been in the crossing when the unextended phase",
        "expired. `unnecessary_rate` is the share of granted extensions after which",
        "nobody was still crossing at the original deadline.",
        "",
        "| Variant | Needed | Missed phases | Requests | Granted | Rejected | Added delay (s) | Unnecessary | Unnecessary rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in variants:
        lines.append(
            "| {variant} | {needed} | {missed} | {requests} | {granted} | {rejected} | {delay} | {unnecessary} | {rate} |".format(
                variant=row["variant"],
                needed=row["phases_needing_extension"],
                missed=row["missed_phases"],
                requests=row["requests"],
                granted=row["granted"],
                rejected=row["rejected"],
                delay=_fmt(row["added_delay_s"], 1),
                unnecessary=row["unnecessary"],
                rate=_fmt(row["unnecessary_rate"], 2),
            )
        )
    lines += [
        "",
        "## Recorded runs (actual closed-loop numbers)",
        "",
        "| Log | Coverage | Requests | Granted | Unnecessary rate | Mean response (s) | Max response (s) | Dry-run requests |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for log, summary in zip(logs, actual):
        lines.append(
            "| {name} | {coverage} | {requests} | {granted} | {rate} | {resp} | {maxr} | {dry} |".format(
                name=Path(log).name,
                coverage=_fmt(summary.get("detection_coverage"), 3),
                requests=summary.get("requests", 0),
                granted=summary.get("granted", 0),
                rate=_fmt(summary.get("unnecessary_rate"), 2),
                resp=_fmt(summary.get("mean_response_s"), 3),
                maxr=_fmt(summary.get("max_response_s"), 3),
                dry=summary.get("dry_run_requests", 0),
            )
        )
    lines += [
        "",
        "## Reading the trade-off",
        "",
        "- A lower speed floor trusts slow measurements more; a higher one plans as if",
        "  everyone were faster and leaves more people unextended (`missed_phases`).",
        "- The early margin asks sooner, which can only add grants earlier, never fewer;",
        "  watch whether `unnecessary` rises.",
        "- `latency budget` widens the guard band for capture/inference/round-trip; too",
        "  small and requests arrive too late to be granted (see `rejected`).",
        "- One grant per cycle caps delay at one extension; check whether any phase",
        "  needed the second grant (`still_crossing_after_extension`).",
        "",
    ]
    return "\n".join(lines)


def _write_plots(variants: list[dict], out_dir: Path) -> list[str]:
    """Trade-off and delay-vs-safety scatter plots. Returns written paths."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    written: list[str] = []
    labels = [row["variant"] for row in variants]
    xs = [100.0 * (row["unnecessary_rate"] or 0.0) for row in variants]
    ys = [row["missed_phases"] for row in variants]
    delays = [row["added_delay_s"] for row in variants]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=140)
    sizes = [40 + 18 * min(d, 20) for d in delays]
    palette = plt.get_cmap("tab20")
    for i, row in enumerate(variants):
        ax.scatter(xs[i], ys[i], s=sizes[i], color=palette(i % 20), label=labels[i], zorder=3)
        ax.annotate(labels[i], (xs[i], ys[i]), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("Unnecessary extension rate (%)")
    ax.set_ylabel("Phases left unextended while someone was still crossing")
    ax.set_title("Counterfactual policy sweep: unnecessary extensions vs missed phases\n(marker size = total added vehicle delay)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=-3)
    fig.tight_layout()
    tradeoff = out_dir / "tradeoff.png"
    fig.savefig(tradeoff)
    plt.close(fig)
    written.append(str(tradeoff))

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=140)
    order = sorted(range(len(variants)), key=lambda i: delays[i])
    ax.barh(
        [labels[i] for i in order],
        [delays[i] for i in order],
        color=[palette(i % 20) for i in order],
    )
    ax.set_xlabel("Total added vehicle delay (s)")
    ax.set_title("Counterfactual policy sweep: added vehicle delay")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    delay_png = out_dir / "delay.png"
    fig.savefig(delay_png)
    plt.close(fig)
    written.append(str(delay_png))
    return written


def _html(markdown_text: str, plots: list[str]) -> str:
    """Self-contained HTML report: tables plus base64 PNG figures."""
    import base64
    import html as html_lib

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Counterfactual policy report</title>",
        "<style>body{font:14px/1.5 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1d1d22}"
        "table{border-collapse:collapse;margin:12px 0;width:100%}th,td{border:1px solid #d0d0d8;padding:5px 8px;text-align:right;font-size:13px}"
        "th{background:#f0f0f4}td:first-child,th:first-child{text-align:left}img{max-width:100%;margin:12px 0;border:1px solid #ddd}"
        "h1,h2{margin-top:24px}code{background:#f3f3f7;padding:1px 4px}</style></head><body>",
    ]
    # Convert the markdown report minimally: headings, tables, paragraphs.
    in_table = False
    for line in markdown_text.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if not in_table:
                parts.append("<table>")
                in_table = True
                tag = "th"
            else:
                tag = "td"
            parts.append(
                "<tr>" + "".join(f"<{tag}>{html_lib.escape(c)}</{tag}>" for c in cells) + "</tr>"
            )
            continue
        if in_table:
            parts.append("</table>")
            in_table = False
        if line.startswith("# "):
            parts.append(f"<h1>{html_lib.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            parts.append(f"<h2>{html_lib.escape(line[3:])}</h2>")
        elif line.startswith("- "):
            parts.append(f"<p>• {html_lib.escape(line[2:])}</p>")
        elif line.strip():
            parts.append(f"<p>{html_lib.escape(line)}</p>")
    if in_table:
        parts.append("</table>")
    for png in plots:
        data = base64.b64encode(Path(png).read_bytes()).decode()
        parts.append(f"<img src='data:image/png;base64,{data}' alt='{html_lib.escape(Path(png).name)}'>")
    parts.append("</body></html>")
    return "\n".join(parts)


def write_report(
    logs: list[str | Path],
    out_dir: str | Path,
    write_plots: bool = True,
) -> dict:
    """Build report.json, report.md, report.html and optional PNG plots."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded = [read_events(path) for path in logs]
    base = policy_from_events(loaded[0]) if loaded else PolicyConfig()
    rows_by_log = [sweep(events, base=base) for events in loaded]
    variants = _aggregate(rows_by_log)
    actual = [evaluate(events) for events in loaded]

    markdown_text = _markdown([str(p) for p in logs], variants, actual)
    (out / "report.md").write_text(markdown_text, encoding="utf-8")

    plots: list[str] = []
    if write_plots:
        plots = _write_plots(variants, out)
    (out / "report.html").write_text(_html(markdown_text, plots), encoding="utf-8")

    result = {
        "logs": [str(p) for p in logs],
        "variants": variants,
        "actual": actual,
        "plots": plots,
    }
    import json

    (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
