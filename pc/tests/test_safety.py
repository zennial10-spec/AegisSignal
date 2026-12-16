"""Road-safety advisory layer, dashboard safety state and optional VLM tests."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from adaptive_crossing.config import load
from adaptive_crossing.controller import CrossingSession
from adaptive_crossing.dashboard import LiveState, _report_page_html, build_app
from adaptive_crossing.events import EventLog
from adaptive_crossing.link import DryRunLink, SimulatedSignal
from adaptive_crossing.metrics import evaluate
from adaptive_crossing.perception import VehicleObservation, PersonObservation
from adaptive_crossing.policy import Pedestrian, PolicyConfig, decide
from adaptive_crossing.protocol import PhaseState
from adaptive_crossing.safety import (
    NightDetector,
    SafetyConfig,
    SafetyMonitor,
    frame_luma,
    person_down,
)
from adaptive_crossing.vlm import VlmAdvisor, VlmConfig


def _zone():
    return load().zone()


def _px(zone, x_m: float, y_m: float) -> tuple[float, float]:
    inv = np.linalg.inv(zone.ground.homography)
    vec = inv @ np.array([x_m, y_m, 1.0])
    return float(vec[0] / vec[2]), float(vec[1] / vec[2])


def _state(phase: str = "PED_GREEN", end_in_ms: int = 16000) -> PhaseState:
    return PhaseState(
        seq=1, cycle=3, phase=phase, phase_ms=12000, elapsed_ms=0,
        end_in_ms=end_in_ms, ext_ms=0, grants=0, pc_link=True,
    )


def _vehicle(zone, track_id: int, x_m: float, y_m: float = 2.0) -> VehicleObservation:
    foot = _px(zone, x_m, y_m)
    return VehicleObservation(
        track_id=track_id,
        vehicle_class="car",
        foot_xy=foot,
        confidence=0.9,
        bbox=(foot[0] - 30, foot[1] - 40, foot[0] + 30, foot[1] + 10),
    )


def _monitor(tmp_path, **overrides):
    events: list[dict] = []
    cfg = SafetyConfig(evidence_dir=str(tmp_path / "evidence"), save_evidence_frames=True, **overrides)
    monitor = SafetyMonitor(
        cfg, _zone(), emit=lambda kind, event: events.append({"kind": kind, **event}),
        evidence_dir=tmp_path / "evidence", session_tag="test",
    )
    return monitor, events


def test_night_detector_hysteresis_and_night_policy_asks_earlier():
    detector = NightDetector(55.0, 75.0)
    assert detector.update(np.full((40, 40, 3), 60, np.uint8)) == (False, False, 60.0)
    night, changed, _ = detector.update(np.zeros((40, 40, 3), np.uint8))
    assert night and changed
    night, changed, _ = detector.update(np.full((40, 40, 3), 60, np.uint8))
    assert night and not changed  # still below the exit hysteresis
    night, changed, _ = detector.update(np.full((40, 40, 3), 100, np.uint8))
    assert not night and changed

    state = PhaseState(
        seq=1, cycle=1, phase="PED_GREEN", phase_ms=12000, elapsed_ms=3000,
        end_in_ms=9000, ext_ms=0, grants=0, pc_link=True,
    )
    ped = Pedestrian(track_id=1, forward_m=4.5, speed_mps=0.6)
    assert decide(state, [ped], PolicyConfig(), night=False).request is False
    night_decision = decide(state, [ped], PolicyConfig(), night=True)
    assert night_decision.request is True
    assert 1000 <= night_decision.want_ms <= 7000


def test_overspeed_estimates_speed_saves_hashed_evidence(tmp_path):
    monitor, events = _monitor(tmp_path, speed_limit_kmh=30.0, overspeed_min_samples=5)
    zone = _zone()
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    state = _state("VEH_GREEN")
    for i in range(9):
        t = i * 0.1
        vehicle = _vehicle(zone, 7, 0.2 + 12.0 * t)  # 12 m/s = 43.2 km/h
        monitor.analyze(image, [], [vehicle], state, [], t)
    overspeed = [e for e in events if e["kind"] == "overspeed"]
    assert len(overspeed) == 1
    event = overspeed[0]
    assert event["speed_kmh"] == pytest.approx(43.2, abs=0.5)
    assert event["limit_kmh"] == 30.0
    assert monitor.max_speed_kmh == pytest.approx(43.2, abs=0.5)
    assert monitor.vehicle_speeds[7] == pytest.approx(12.0, abs=0.2)

    evidence = tmp_path / "evidence" / event["evidence_file"]
    assert evidence.is_file()
    assert event["evidence_sha256"] == hashlib.sha256(evidence.read_bytes()).hexdigest()


def test_conflict_and_near_miss_are_advisory_events(tmp_path):
    monitor, events = _monitor(tmp_path)
    zone = _zone()
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    state = _state("PED_GREEN")
    ped_pixel = _px(zone, 3.5, 2.0)
    ped_obs = PersonObservation(
        track_id=2, foot_xy=ped_pixel, confidence=0.9,
        bbox=(ped_pixel[0] - 15, ped_pixel[1] - 40, ped_pixel[0] + 15, ped_pixel[1]),
    )
    ped = Pedestrian(track_id=2, forward_m=2.0, speed_mps=0.6)
    for i in range(4):  # stop before the vehicle passes the pedestrian
        t = i * 0.1
        vehicle = _vehicle(zone, 4, 0.5 + 8.0 * t)
        monitor.analyze(image, [ped_obs], [vehicle], state, [ped], t)
    kinds = [e["kind"] for e in events]
    assert "conflict" in kinds
    assert "near_miss" in kinds
    conflict = next(e for e in events if e["kind"] == "conflict")
    near_miss = next(e for e in events if e["kind"] == "near_miss")
    assert conflict["severity"] == "critical"
    assert conflict["peds_in_crossing"] == 1
    assert near_miss["ttc_s"] <= 2.0
    assert near_miss["closing_mps"] > 0.0
    assert near_miss["distance_m"] > 0.5  # approaching, not after passing
    assert near_miss["ped_track_id"] == 2
    # Safety analysis is read-only on the phase state: nothing went to a link.
    assert state.grants == 0 and state.ext_ms == 0


def test_stopped_vehicle_in_crossing_raises_possible_incident(tmp_path):
    monitor, events = _monitor(tmp_path, stopped_vehicle_s=1.5)
    zone = _zone()
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    state = _state("VEH_GREEN")
    vehicle = _vehicle(zone, 9, 3.0, 2.0)
    for i in range(19):
        monitor.analyze(image, [], [vehicle], state, [], i * 0.1)
    incident = [e for e in events if e["kind"] == "possible_incident"]
    assert len(incident) == 1
    assert incident[0]["in_crossing"] is True
    assert incident[0]["stopped_s"] >= 1.5
    assert incident[0]["evidence_file"]


def test_person_down_heuristic_and_event(tmp_path):
    zone = _zone()
    keypoints = np.zeros((17, 3), dtype=np.float32)
    for idx in (5, 6):
        keypoints[idx] = (270.0, 350.0, 0.9)
    for idx in (11, 12):
        keypoints[idx] = (350.0, 350.0, 0.9)
    bbox = (260.0, 325.0, 380.0, 405.0)
    assert person_down(bbox, keypoints) is True
    assert person_down(bbox, None) is False

    monitor, events = _monitor(tmp_path, fall_min_frames=2)
    obs = PersonObservation(
        track_id=5, foot_xy=zone.centroid, confidence=0.9, bbox=bbox, keypoints=keypoints
    )
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    state = _state("PED_GREEN")
    monitor.analyze(image, [obs], [], state, [Pedestrian(5, 1.0, 0.4)], 0.0)
    assert not [e for e in events if e["kind"] == "pedestrian_down"]
    monitor.analyze(image, [obs], [], state, [Pedestrian(5, 1.0, 0.4)], 0.1)
    fall = [e for e in events if e["kind"] == "pedestrian_down"]
    assert len(fall) == 1
    assert fall[0]["severity"] == "critical"
    assert fall[0]["evidence_file"]


def _beacon_image(on: bool) -> np.ndarray:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    if on:
        image[20:60, 20:60] = (0, 0, 255)      # BGR red
        image[20:60, 80:120] = (255, 0, 0)    # BGR blue
    return image


def test_flashing_beacon_emergency_alert_requires_vehicle_and_is_advisory(tmp_path):
    monitor, events = _monitor(tmp_path, emergency_min_flashes=2)
    zone = _zone()
    vehicle = _vehicle(zone, 11, 3.0, 2.0)
    state = _state("VEH_GREEN")
    assert frame_luma(_beacon_image(True)) > 0
    monitor.analyze(_beacon_image(True), [], [vehicle], state, [], 0.0)
    monitor.analyze(_beacon_image(False), [], [vehicle], state, [], 0.5)
    assert not [e for e in events if e["kind"] == "emergency_vehicle"]
    monitor.analyze(_beacon_image(True), [], [vehicle], state, [], 1.0)
    alerts = [e for e in events if e["kind"] == "emergency_vehicle"]
    assert len(alerts) == 1
    assert alerts[0]["advisory_only"] is True
    assert alerts[0]["vehicle_ids"] == [11]
    assert alerts[0]["vehicle_classes"] == ["car"]
    assert monitor.emergency_active(1.0) is True
    assert monitor.emergency_active(100.0) is False

    # Without any vehicle present the beacon cue stays quiet by default.
    empty_monitor, empty_events = _monitor(tmp_path / "novehicle", emergency_min_flashes=2)
    for t, on in ((0.0, True), (0.5, False), (1.0, True)):
        empty_monitor.analyze(_beacon_image(on), [], [], state, [], t)
    assert not [e for e in empty_events if e["kind"] == "emergency_vehicle"]


def test_vlm_advisor_is_async_and_returns_advisory_event():
    def infer(image):
        time.sleep(0.02)
        return "Two people wait at the kerb; a car is stopped before the crossing."

    advisor = VlmAdvisor(VlmConfig(enabled=True, model="stub-vlm", interval_s=0), infer=infer)
    try:
        assert advisor.submit(np.zeros((32, 48, 3), np.uint8), "conflict") is True
        results: list[dict] = []
        deadline = time.monotonic() + 3.0
        while not results and time.monotonic() < deadline:
            results.extend(advisor.drain())
            time.sleep(0.02)
        assert results, "VLM worker did not produce an event"
        event = results[0]
        assert event["kind"] == "vlm_advisory"
        assert event["review_required"] is True
        assert event["advisory_only"] is True
        assert event["reason"] == "conflict"
        assert event["model"] == "stub-vlm"
        assert "kerb" in event["text"]
        status = advisor.status()
        assert status["runs"] == 1 and status["errors"] == 0
    finally:
        advisor.close()

    bad = VlmAdvisor(
        VlmConfig(enabled=True, model="stub-vlm", interval_s=0),
        infer=lambda image: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    try:
        event = bad.analyze_sync(np.zeros((8, 8, 3), np.uint8), "manual")
        assert event["kind"] == "vlm_error"
        assert "boom" in event["message"]
        assert bad.status()["errors"] == 1
    finally:
        bad.close()


def test_vlm_latest_frame_wins_while_worker_busy():
    started = threading.Event()
    release = threading.Event()
    seen: list[str] = []

    def slow(image):
        seen.append("call")
        started.set()
        release.wait(timeout=2.0)
        return "latest frame note"

    advisor = VlmAdvisor(VlmConfig(enabled=True, model="stub-vlm", interval_s=0), infer=slow)
    try:
        frame1 = np.zeros((8, 8, 3), np.uint8)
        frame2 = np.ones((8, 8, 3), np.uint8)
        advisor.submit(frame1, "periodic")
        assert started.wait(timeout=2.0)
        advisor.submit(frame2, "conflict")
        advisor.submit(frame2, "near_miss")  # replaces the unstarted pending job
        assert advisor.status()["dropped"] == 1
        release.set()
        results: list[dict] = []
        deadline = time.monotonic() + 3.0
        while len(results) < 2 and time.monotonic() < deadline:
            results.extend(advisor.drain())
            time.sleep(0.02)
        assert len(seen) == 2
        assert [r["reason"] for r in results] == ["periodic", "near_miss"]
    finally:
        release.set()
        advisor.close()


def test_dashboard_safety_routes_and_evidence_guard(tmp_path):
    state = LiveState()
    state.evidence_dir = str(tmp_path)
    (tmp_path / "test-00000-overspeed.jpg").write_bytes(b"fake-jpeg-bytes")
    state.record_safety(
        {
            "kind": "overspeed",
            "severity": "warning",
            "message": "vehicle #7 estimated 43 km/h",
            "evidence_file": "test-00000-overspeed.jpg",
        }
    )
    assert state.safety_events()[0]["at"]
    app = build_app(state)
    routes = {getattr(route, "path", ""): route for route in app.routes}
    assert "/safety" in routes and "/evidence/{name}" in routes

    safety_response = routes["/safety"].endpoint()
    payload = json.loads(safety_response.body)
    assert payload["advisory_only"] is True
    assert payload["events"][0]["kind"] == "overspeed"

    evidence_route = routes["/evidence/{name}"].endpoint
    ok = evidence_route("test-00000-overspeed.jpg")
    assert ok.status_code == 200 and ok.body == b"fake-jpeg-bytes"
    assert evidence_route("../test-00000-overspeed.jpg").status_code == 404
    assert evidence_route("not-a-jpg.txt").status_code == 404
    assert evidence_route("missing.jpg").status_code == 404
    from adaptive_crossing.dashboard import PAGE

    assert "escapeHtml(e.text)" in PAGE  # VLM/event text is not injected as HTML


def test_report_page_includes_safety_summary_and_event_link(tmp_path):
    log_path = tmp_path / "session.jsonl"
    log = EventLog(log_path)
    log.write("run", camera="stub", transport="dry_run", dry_run=True)
    log.write(
        "safety", kind="overspeed", severity="warning", message="vehicle #7 estimated 43 km/h",
        evidence_file="test-00000-overspeed.jpg", evidence_sha256="abc",
    )
    log.write("end", frames=10, frames_with_people=10, observations=10, requests=0,
              granted=0, rejected=0, extensions_ms=0,
              safety={"counts": {"overspeed": 1}, "max_speed_kmh": 43.2, "night_frames": 0,
                      "vehicle_observations": 5, "events": 1})
    log.close()
    summary = evaluate(log_path)
    assert summary["safety_counts"] == {"overspeed": 1}
    assert summary["safety"]["max_speed_kmh"] == 43.2
    html = _report_page_html(summary)
    assert "Road-safety advisory layer" in html
    assert "overspeed" in html
    assert "/evidence/test-00000-overspeed.jpg" in html


class _BrightSource:
    name = "stub"

    def __init__(self, frames: int = 6) -> None:
        self.left = frames

    def read(self):
        from adaptive_crossing.capture import Frame

        if self.left <= 0:
            return None
        self.left -= 1
        image = np.full((480, 640, 3), 120, dtype=np.uint8)
        return Frame(6 - self.left, image, 0.0)

    def close(self) -> None:
        pass


class _StubPerception:
    def __init__(self, foot: tuple[float, float]) -> None:
        self.foot = foot
        self.vehicle_calls = 0

    def process(self, image):
        return [
            PersonObservation(
                track_id=1, foot_xy=self.foot, confidence=0.9,
                bbox=(self.foot[0] - 20, self.foot[1] - 80,
                      self.foot[0] + 20, self.foot[1]),
            )
        ]

    def process_vehicles(self, image):
        self.vehicle_calls += 1
        return []


def test_controller_runs_vehicle_detector_on_configured_cadence(tmp_path):
    cfg = load()
    cfg = replace(
        cfg,
        perception=replace(cfg.perception, vehicle_every_n_frames=2),
        safety=replace(cfg.safety, evidence_dir=str(tmp_path / "evidence")),
    )
    perception = _StubPerception((320.0, 468.0))
    log = EventLog(tmp_path / "cadence.jsonl")
    signal = SimulatedSignal(cycle=(("PED_GREEN", 7000),))
    session = CrossingSession(
        cfg, DryRunLink(signal), _BrightSource(6), perception, log=log, dry_run=True
    )
    stats = session.run()
    assert stats.frames == 6
    assert perception.vehicle_calls == 3  # frames 1, 3, 5
    assert len(stats.vehicle_inference_s) == 3
    assert len(stats.person_inference_s) == 6
    summary = evaluate(tmp_path / "cadence.jsonl")
    assert summary["duration_s"] is not None and summary["fps"] is not None
    assert summary["mean_person_inference_s"] is not None


def test_controller_logs_night_mode_safety_event(tmp_path):
    cfg = load()
    cfg = replace(cfg, safety=replace(cfg.safety, evidence_dir=str(tmp_path / "evidence")))
    log = EventLog(tmp_path / "night.jsonl")
    signal = SimulatedSignal(cycle=(("PED_GREEN", 7000),))
    session = CrossingSession(
        cfg, DryRunLink(signal), _BrightSource(3), _StubPerception((320.0, 468.0)),
        log=log, dry_run=True,
    )
    stats = session.run()
    # _BrightSource is bright (no night). Use a dark frame session on the same path.
    assert stats.safety_counts.get("night_mode", 0) == 0

    class DarkSource(_BrightSource):
        def read(self):
            frame = super().read()
            if frame is None:
                return None
            return type(frame)(frame.index, np.zeros_like(frame.image), frame.captured_at)

    log2 = EventLog(tmp_path / "dark.jsonl")
    session2 = CrossingSession(
        cfg, DryRunLink(SimulatedSignal(cycle=(("PED_GREEN", 7000),))),
        DarkSource(3), _StubPerception((320.0, 468.0)), log=log2, dry_run=True,
    )
    stats2 = session2.run()
    assert stats2.safety_counts.get("night_mode", 0) == 1
    summary = evaluate(tmp_path / "dark.jsonl")
    assert summary["safety_counts"].get("night_mode") == 1
    safety_rows = [e for e in summary["safety_events"] if e.get("kind") == "night_mode"]
    assert len(safety_rows) == 1 and safety_rows[0]["on"] is True


def test_controller_drains_vlm_advisory_without_blocking_control(tmp_path):
    class FakeVlm:
        def __init__(self) -> None:
            self.submitted: list[str] = []
            self.closed = False

        def submit(self, image, reason="periodic"):
            self.submitted.append(reason)
            return True

        def drain(self):
            if self.submitted and not getattr(self, "_sent", False):
                self._sent = True
                return [
                    {
                        "kind": "vlm_advisory",
                        "severity": "info",
                        "message": "a person waits at the kerb",
                        "text": "a person waits at the kerb",
                        "reason": self.submitted[0],
                        "model": "fake-vlm",
                        "advisory_only": True,
                        "review_required": True,
                    }
                ]
            return []

        def status(self):
            return {"runs": 1, "errors": 0, "dropped": 0, "pending": False,
                    "last_text": "a person waits at the kerb"}

        def close(self):
            self.closed = True

    cfg = load()
    cfg = replace(
        cfg,
        safety=replace(cfg.safety, enabled=False),
        vlm=replace(cfg.vlm, enabled=True, model="fake-vlm", interval_s=5.0),
    )
    fake = FakeVlm()
    log = EventLog(tmp_path / "vlm.jsonl")
    signal = SimulatedSignal(cycle=(("PED_GREEN", 7000),))
    session = CrossingSession(
        cfg, DryRunLink(signal), _BrightSource(3), _StubPerception((320.0, 468.0)),
        log=log, dry_run=True, vlm=fake,
    )
    stats = session.run()
    assert fake.submitted == ["periodic"]
    assert fake.closed is True
    assert stats.safety_counts.get("vlm_advisory") == 1
    assert stats.vlm["runs"] == 1
    summary = evaluate(tmp_path / "vlm.jsonl")
    assert summary["safety_counts"].get("vlm_advisory") == 1
    event = next(e for e in summary["safety_events"] if e.get("kind") == "vlm_advisory")
    assert event["review_required"] is True
    assert event["advisory_only"] is True


def test_config_yaml_loads_safety_and_vlm_sections():
    cfg = load()
    assert cfg.safety.enabled is True
    assert cfg.safety.speed_limit_kmh == 30.0
    assert cfg.safety.night_luma_threshold == 55.0
    assert cfg.perception.vehicle_every_n_frames == 2
    assert cfg.vlm.enabled is False
    assert "overspeed" in cfg.vlm.trigger_kinds


def test_vehicle_log_produces_traffic_calming_statistics(tmp_path):
    log = EventLog(tmp_path / "vehicles.jsonl")
    log.write("run", camera="stub", transport="dry_run", dry_run=True,
              speed_limit_kmh=30.0, speed_tolerance_kmh=5.0)
    log.write("vehicles", vehicles=[
        {"id": 1, "v_kmh": 20.0}, {"id": 2, "v_kmh": 45.0},
    ])
    log.write("vehicles", vehicles=[{"id": 1, "v_kmh": 25.0}, {"id": 2, "v_kmh": None}])
    log.write("end", frames=10, frames_with_people=0, observations=0, requests=0,
              granted=0, rejected=0, extensions_ms=0, safety={})
    log.close()
    summary = evaluate(tmp_path / "vehicles.jsonl")
    safety = summary["safety"]
    assert safety["vehicles_tracked"] == 2
    assert safety["speed_samples"] == 3
    assert safety["mean_speed_kmh"] == 30.0
    assert safety["p95_speed_kmh"] == 45.0
    assert safety["overspeed_sample_share"] == pytest.approx(1 / 3, abs=0.001)


def test_incident_export_verifies_hash_and_is_review_only(tmp_path):
    from tools.export_incidents import export_incidents

    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    data = b"evidence-jpeg"
    (evidence_dir / "run-00000-overspeed.jpg").write_bytes(data)
    log = EventLog(tmp_path / "incident.jsonl")
    log.write("safety", kind="overspeed", severity="warning", message="estimated 43 km/h",
              evidence_file="run-00000-overspeed.jpg",
              evidence_sha256=hashlib.sha256(data).hexdigest())
    log.close()
    out = tmp_path / "bundle.zip"
    result = export_incidents(tmp_path / "incident.jsonl", out, evidence_dir)
    assert result["count"] == 1
    import zipfile

    with zipfile.ZipFile(out) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["review_required"] is True
        assert manifest["advisory_only"] is True
        assert manifest["count"] == 1
        assert manifest["incidents"][0]["hash_verified"] is True
        assert manifest["incidents"][0]["event"]["kind"] == "overspeed"
        assert bundle.read("evidence/run-00000-overspeed.jpg") == data

    log2 = EventLog(tmp_path / "bad.jsonl")
    log2.write("safety", kind="overspeed", evidence_file="run-00000-overspeed.jpg",
               evidence_sha256="wrong")
    log2.close()
    with pytest.raises(ValueError, match="invalid SHA-256"):
        export_incidents(tmp_path / "bad.jsonl", tmp_path / "bad.zip", evidence_dir)

    log3 = EventLog(tmp_path / "nohash.jsonl")
    log3.write("safety", kind="overspeed", evidence_file="run-00000-overspeed.jpg")
    log3.close()
    with pytest.raises(ValueError, match="missing or invalid SHA-256"):
        export_incidents(tmp_path / "nohash.jsonl", tmp_path / "nohash.zip", evidence_dir)
