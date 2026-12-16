"""Counterfactual replay tests on synthetic track logs."""

from __future__ import annotations

import json

import pytest

from adaptive_crossing.policy import PolicyConfig
from adaptive_crossing.replay import simulate, sweep, write_report


def _write_log(path, events):
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


def slow_crossing_log(speed: float = 0.6, start_m: float = 10.0):
    """12 s pedestrian phase, a 0.6 m/s walker still well inside at the deadline."""
    events = [
        {
            "t": "run",
            "ts": 0.0,
            "camera": "stub",
            "transport": "dry_run",
            "dry_run": False,
            "policy": {"walk_speed_floor_mps": 0.6, "early_margin_s": 0.0},
        },
        {
            "t": "phase",
            "ts": 100.0,
            "cycle": 1,
            "phase": "PED_GREEN",
            "end_in_ms": 12000,
            "ext_ms": 0,
            "grants": 0,
        },
    ]
    for i in range(42):
        ts = 100.0 + i * 0.5
        elapsed = ts - 100.0
        fwd = max(start_m - speed * elapsed, -0.5)
        events.append(
            {
                "t": "tracks",
                "ts": ts,
                "phase": "PED_GREEN",
                "cycle": 1,
                "in_zone": [
                    {
                        "id": 1,
                        "fwd_m": round(fwd, 3),
                        "lateral_m": 1.0,
                        "v_mps": speed,
                        "conf": 0.9,
                        "state": "crossing",
                        "hesitating": False,
                        "hint": None,
                    }
                ]
                if fwd > 0
                else [],
            }
        )
    return events


def fast_crossing_log():
    """6 s pedestrian phase, a brisk walker clears well before the deadline."""
    events = [
        {"t": "run", "ts": 0.0, "camera": "stub", "transport": "dry_run", "dry_run": False, "policy": {}},
        {
            "t": "phase",
            "ts": 100.0,
            "cycle": 1,
            "phase": "PED_GREEN",
            "end_in_ms": 6000,
            "ext_ms": 0,
            "grants": 0,
        },
    ]
    for i in range(15):
        ts = 100.0 + i * 0.5
        elapsed = ts - 100.0
        fwd = max(4.5 - 1.0 * elapsed, -0.5)
        events.append(
            {
                "t": "tracks",
                "ts": ts,
                "phase": "PED_GREEN",
                "cycle": 1,
                "in_zone": [
                    {
                        "id": 2,
                        "fwd_m": round(fwd, 3),
                        "lateral_m": 1.0,
                        "v_mps": 1.0,
                        "conf": 0.9,
                        "state": "crossing",
                        "hesitating": False,
                        "hint": None,
                    }
                ]
                if fwd > 0
                else [],
            }
        )
    return events


def test_fixed_baseline_strands_slow_pedestrian():
    result = simulate(slow_crossing_log(), fixed=True)
    assert result["phases_needing_extension"] == 1
    assert result["missed_phases"] == 1
    assert result["granted"] == 0
    assert result["added_delay_s"] == 0


def test_current_policy_covers_slow_pedestrian_with_dynamic_grant():
    result = simulate(slow_crossing_log())
    assert result["phases_needing_extension"] == 1
    assert result["missed_phases"] == 0
    assert result["granted"] == 1
    # Needed margin is small early -> dynamic ask well below the 7 s cap.
    assert 0 < result["extensions_ms"] < 7000
    assert result["unnecessary"] == 0
    assert result["unnecessary_rate"] == 0.0


def test_early_margin_can_cause_an_unnecessary_extension():
    cfg = PolicyConfig(early_margin_s=1.5)
    result = simulate(fast_crossing_log(), policy=cfg)
    assert result["phases_needing_extension"] == 0
    assert result["granted"] == 1
    assert result["unnecessary"] == 1
    assert result["unnecessary_rate"] == 1.0


def test_speed_floor_sweep_shows_missed_tradeoff():
    rows = sweep(slow_crossing_log())
    by_name = {row["variant"]: row for row in rows}
    assert by_name["fixed-time baseline"]["missed_phases"] == 1
    assert by_name["current policy"]["missed_phases"] == 0
    # At the 1.2 m/s signed design speed the slow walker looks nearly done, so the
    # ask happens far too late and the extension is too small: the person is still
    # crossing after it expires. The accessibility floor prevents exactly that.
    design = by_name["design speed 1.2 m/s"]
    assert design["still_crossing_after_extension"] == 1
    assert design["extensions_ms"] < by_name["current policy"]["extensions_ms"]
    assert by_name["one grant per cycle"]["granted"] <= 1


def test_write_report_creates_json_markdown_html(tmp_path):
    log_path = tmp_path / "session.jsonl"
    _write_log(log_path, slow_crossing_log())
    out = tmp_path / "report"
    result = write_report([log_path], out, write_plots=True)
    assert result["variants"]
    assert (out / "report.json").exists()
    assert (out / "report.md").exists()
    assert (out / "report.html").exists()
    assert "<table>" in (out / "report.html").read_text(encoding="utf-8")
    assert (out / "tradeoff.png").exists()
    assert (out / "delay.png").exists()
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["logs"] == [str(log_path)]


def test_replay_handles_empty_or_phase_only_log():
    events = [{"t": "run", "ts": 0.0, "policy": {}}]
    result = simulate(events)
    assert result["phases_observed"] == 0
    assert result["requests"] == 0
