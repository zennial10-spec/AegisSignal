"""End-to-end loop test with a stub camera and a simulated signal.

No model, no hardware, no video files: a fake perception stage returns one pedestrian
at a chosen pixel, and the real controller, policy, link and event log all run. This
is the test that proves a request actually travels the whole path and comes back
granted — the thing most likely to break silently.
"""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_crossing.config import Config, load
from adaptive_crossing.controller import CrossingSession
from adaptive_crossing.events import EventLog
from adaptive_crossing.link import DryRunLink, LinkError, SimulatedSignal
from adaptive_crossing.metrics import evaluate
from adaptive_crossing.perception import PersonObservation

# Inside the default crosswalk polygon (y grows downward, so 468 is the near curb).
NEAR_CURB = (320.0, 468.0)
FAR_CURB = (320.0, 310.0)


class StubSource:
    """Yields blank frames, then runs dry."""

    name = "stub"

    def __init__(self, frames: int = 6) -> None:
        self._left = frames

    def read(self):
        from adaptive_crossing.capture import Frame

        if self._left <= 0:
            return None
        self._left -= 1
        return Frame(6 - self._left, np.zeros((480, 640, 3), dtype=np.uint8), 0.0)

    def close(self) -> None:
        pass


class StubPerception:
    def __init__(self, foot: tuple[float, float], track_id: int = 2) -> None:
        self.foot = foot
        self.track_id = track_id

    def process(self, image) -> list[PersonObservation]:
        return [
            PersonObservation(
                track_id=self.track_id,
                foot_xy=self.foot,
                confidence=0.9,
                bbox=(self.foot[0] - 20, self.foot[1] - 80, self.foot[0] + 20, self.foot[1]),
            )
        ]


def ped_phase_signal(phase_ms: int = 7000) -> SimulatedSignal:
    """A simulated MCU that is already in a pedestrian phase."""
    return SimulatedSignal(cycle=(("PED_GREEN", phase_ms),))


def run_session(foot, dry_run=False, phase_ms=7000, frames=6, tmp_path=None):
    cfg: Config = load()
    link = DryRunLink(ped_phase_signal(phase_ms))
    log = EventLog(tmp_path / "session.jsonl") if tmp_path else None
    session = CrossingSession(
        cfg, link, StubSource(frames), StubPerception(foot), log=log, dry_run=dry_run
    )
    stats = session.run()
    return session, stats, tmp_path / "session.jsonl" if tmp_path else None


def test_slow_pedestrian_near_curb_triggers_one_request(tmp_path):
    session, stats, log_path = run_session(NEAR_CURB, tmp_path=tmp_path)
    assert stats.requests == 1
    assert stats.granted == 1
    assert 0 < stats.extensions_ms <= 7000
    assert log_path.exists()


def test_ack_loss_is_recovered_from_state_without_double_grant():
    from adaptive_crossing.link import DryRunLink
    from adaptive_crossing.protocol import Ack, Extend

    class AckDroppingLink(DryRunLink):
        def __init__(self, signal):
            super().__init__(signal)
            self.dropped = False

        def send(self, message):
            if isinstance(message, Extend):
                # Apply on the simulated firmware but swallow the ack once.
                self._acks.append(self.signal.extend(message))
                if not self.dropped:
                    self.dropped = True
                    self._acks.clear()
                return
            super().send(message)

    cfg = load()
    link = AckDroppingLink(ped_phase_signal())
    session = CrossingSession(cfg, link, StubSource(8), StubPerception(NEAR_CURB))
    stats = session.run()
    assert stats.requests == 1
    assert stats.granted == 1
    assert stats.extensions_ms > 0


def test_request_is_not_repeated_every_frame(tmp_path):
    # Six frames, same track: one ask, not six.
    _, stats, _ = run_session(NEAR_CURB, frames=12, tmp_path=tmp_path)
    assert stats.requests == 1


def test_pedestrian_already_across_does_not_trigger(tmp_path):
    _, stats, _ = run_session(FAR_CURB, tmp_path=tmp_path)
    assert stats.requests == 0
    assert stats.granted == 0


def test_dry_run_logs_decision_without_asking(tmp_path):
    _, stats, log_path = run_session(NEAR_CURB, dry_run=True, tmp_path=tmp_path)
    assert stats.requests == 1
    assert stats.granted == 0
    summary = evaluate(log_path)
    assert summary["dry_run_requests"] == 1
    assert summary["granted"] == 0


def test_session_log_records_phase_and_tracks(tmp_path):
    _, _, log_path = run_session(NEAR_CURB, tmp_path=tmp_path)
    summary = evaluate(log_path)
    assert summary["frames"] == 6
    assert summary["frames_with_people"] == 6
    assert summary["detection_coverage"] == pytest.approx(1.0)


def test_link_drop_falls_back_to_fixed_timing_and_keeps_running():
    class FlakyLink(DryRunLink):
        def __init__(self, signal):
            super().__init__(signal)
            self.calls = 0

        def poll(self):
            self.calls += 1
            if self.calls == 2:
                raise LinkError("wifi hiccup")
            return super().poll()

    cfg = load()
    session = CrossingSession(
        cfg, FlakyLink(ped_phase_signal()), StubSource(5), StubPerception(NEAR_CURB)
    )
    stats = session.run()
    assert stats.frames == 5


def test_mobility_aid_hints_attach_to_the_overlapping_person():
    from adaptive_crossing.perception import (
        PersonObservation,
        attach_mobility_hints,
    )

    person = PersonObservation(
        track_id=1,
        foot_xy=(100.0, 200.0),
        confidence=0.9,
        bbox=(80.0, 100.0, 120.0, 200.0),
    )
    # A cane box mostly inside the padded person bbox.
    out = attach_mobility_hints(
        [person],
        [("cane", 0.85, (95.0, 130.0, 115.0, 195.0))],
    )
    assert out[0].mobility_hint == "cane"
    # Unrelated aid box far away is not attached.
    other = attach_mobility_hints(
        [person],
        [("walker", 0.9, (500.0, 500.0, 540.0, 590.0))],
    )
    assert other[0].mobility_hint is None
    # Unknown aid class (or normalized class 0 person) is ignored by _aid_boxes;
    # attach helper only tags known hints it is given.
    assert attach_mobility_hints([person], [])[0].mobility_hint is None


def test_dropped_camera_reconnects_without_ending_session(tmp_path, monkeypatch):
    import adaptive_crossing.controller as controller_module
    from adaptive_crossing.capture import FrameSource
    from adaptive_crossing.capture import Frame as CaptureFrame

    class DroppingSource(FrameSource):
        name = "esp32"

        def __init__(self, frames: int) -> None:
            self.left = frames

        def read(self):
            if self.left <= 0:
                return None
            self.left -= 1
            return CaptureFrame(1, np.zeros((480, 640, 3), dtype=np.uint8), 0.0)

        def close(self) -> None:
            pass

    replacement = DroppingSource(3)
    replacement.name = "stub"  # let the run finish once the replacement drains
    monkeypatch.setattr(controller_module, "open_source", lambda camera: replacement)
    cfg = load()
    cfg = __import__("dataclasses").replace(
        cfg, camera=__import__("dataclasses").replace(cfg.camera, source="esp32", reconnect_s=0.0)
    )
    log = EventLog(tmp_path / "reconnect.jsonl")
    session = CrossingSession(
        cfg, DryRunLink(ped_phase_signal()), DroppingSource(2), StubPerception(NEAR_CURB), log=log
    )
    stats = session.run()
    # 2 frames from the dropped source, then 3 from the replacement; its drain ends
    # the run because the replacement is not a live-camera source.
    assert stats.frames == 5
    text = (tmp_path / "reconnect.jsonl").read_text(encoding="utf-8")
    assert '"t": "reconnect"' in text and '"t": "reconnected"' in text


def test_no_state_means_no_request(tmp_path):
    """A link that never reports a phase must not produce speculative requests."""
    cfg = load()
    session = CrossingSession(
        cfg, DryRunLink(SimulatedSignal(cycle=(("PED_GREEN", 7000),))),
        StubSource(3), StubPerception(NEAR_CURB),
    )
    session.current_state = lambda now: None  # type: ignore[assignment]
    stats = session.run()
    assert stats.requests == 0
