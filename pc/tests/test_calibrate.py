"""Calibration wizard helpers and dashboard state tests."""

from __future__ import annotations

import pytest

from adaptive_crossing.calibrate import build_calibration, save_calibration
from adaptive_crossing.dashboard import LiveState, build_app
from adaptive_crossing.events import EventLog

CORNERS = [[80, 470], [560, 470], [520, 300], [120, 300]]


def test_build_calibration_maps_tape_measurements_to_ground_corners():
    block = build_calibration(CORNERS, 6.0, 4.0, width_px=640, height_px=480)
    assert block["crossing_length_m"] == 4.0
    assert block["crossing_width_m"] == 6.0
    assert block["image_corners"] == [[80.0, 470.0], [560.0, 470.0], [520.0, 300.0], [120.0, 300.0]]
    assert block["ground_corners"] == [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]
    assert block["crosswalk_polygon"] == block["image_corners"]


def test_build_calibration_rejects_bad_input():
    with pytest.raises(ValueError):
        build_calibration(CORNERS[:3], 6.0, 4.0)
    with pytest.raises(ValueError):
        build_calibration(CORNERS, 0.0, 4.0)
    with pytest.raises(ValueError):
        build_calibration(CORNERS, 6.0, -1.0)
    with pytest.raises(ValueError):
        build_calibration([[0, 0], [10, 0], [10, 10], [0, 10]], 6.0, 4.0)  # tiny area
    with pytest.raises(ValueError):
        build_calibration([[0, 0], [1, 1], [2, 2], [3, 3]], 6.0, 4.0)  # degenerate/too small
    with pytest.raises(ValueError):
        build_calibration([[700, 10], [600, 10], [600, 20], [700, 20]], 6.0, 4.0, width_px=640)


def test_build_calibration_rejects_collinear_spread_points():
    with pytest.raises(ValueError):
        build_calibration([[50, 400], [150, 300], [250, 200], [350, 100]], 6.0, 4.0)


def test_save_calibration_replaces_only_calibration_block(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "camera:\n  source: esp32  # keep me\n\n"
        "calibration:\n  crossing_length_m: 4.0\n  image_corners: [[1,2]]\n\n"
        "policy:\n  reaction_s: 1.0  # keep this too\n",
        encoding="utf-8",
    )
    block = build_calibration(CORNERS, 6.0, 4.0)
    save_calibration(path, block)
    text = path.read_text(encoding="utf-8")
    assert "# keep me" in text
    assert "# keep this too" in text
    import yaml

    parsed = yaml.safe_load(text)
    assert parsed["calibration"]["crossing_length_m"] == 4.0
    assert parsed["calibration"]["image_corners"][0] == [80.0, 470.0]
    assert parsed["camera"]["source"] == "esp32"
    assert parsed["policy"]["reaction_s"] == 1.0


def test_live_state_history_throttles_but_keeps_requests():
    state = LiveState()
    for i in range(5):
        state.publish(b"jpeg", {"frames": i}, sample={"end_in_s": 5.0, "request": False, "phase": "PED_GREEN"})
    # All five publish at nearly the same monotonic time -> one throttled sample.
    assert len(state.history()) == 1
    state.publish(b"jpeg", {"frames": 6}, sample={"end_in_s": 4.0, "request": True, "want_ms": 1000})
    assert len(state.history()) == 2
    assert state.history()[-1]["request"] is True


def test_live_state_report_summary_reads_current_log(tmp_path):
    state = LiveState()
    assert state.report_summary()["available"] is False
    log_path = tmp_path / "session.jsonl"
    log = EventLog(log_path)
    log.write("run", camera="stub", transport="dry_run", dry_run=True)
    log.write("phase", cycle=1, phase="PED_GREEN", end_in_ms=6000, ext_ms=0, grants=0)
    log.write("decision", id="1:0", cycle=1, phase="PED_GREEN", remaining_s=4.0, want_ms=1000,
              at_risk=[1], worst_track=1, required_s=5.4, track_age_s=0.5, dry_run=True)
    log.write("tracks", cycle=1, phase="PED_GREEN",
              in_zone=[{"id": 1, "fwd_m": 2.0, "v_mps": 0.5}])
    log.write("end", frames=10, frames_with_people=10, observations=10, requests=1,
              granted=0, rejected=0, extensions_ms=0)
    log.close()
    state.log_path = str(log_path)
    summary = state.report_summary()
    assert summary["available"] is True
    assert summary["frames"] == 10
    assert summary["dry_run_requests"] == 1


def test_dashboard_exposes_calibration_and_report_routes():
    app = build_app(LiveState())
    paths = {getattr(route, "path", "") for route in app.routes}
    for expected in ("/", "/status", "/history", "/report.json", "/report", "/report.csv",
                     "/calibrate", "/api/calibration", "/snapshot.jpg", "/history.csv"):
        assert expected in paths
