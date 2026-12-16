"""The session loop: frames in, decisions out, everything logged.

One pass of the loop:

    frame -> perception -> ground plane -> speed estimate -> pedestrians
          -> firmware state -> decision -> (maybe) request -> events

The loop is deliberately synchronous and single-threaded. At 10-20 fps with a
sub-100 ms decision, a simple loop beats a pipeline, and a simple loop is what you
can defend in a report and debug at 2 a.m. before a deadline.

Freshness rule: the firmware reports ``end_in_ms`` when it *sends*. By the time the
PC acts on it, that number is stale. So the state is projected forward using the
local monotonic clock, which is the same clock used to measure our own latency.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from .capture import Frame, FrameSource, open_source
from .config import Config
from .events import EventLog
from .link import Link, LinkError
from .perception import Perception, PersonObservation
from .policy import Decision, Pedestrian, decide
from .protocol import Ack, Extend, Hello, PhaseState, Ping
from .safety import AlertDispatcher, SafetyMonitor
from .vlm import VlmAdvisor
from .zone import SpeedEstimator

#: Log a track snapshot every N frames (~3 Hz at 15 fps): enough to replay, small
#: enough to read.
TRACK_LOG_EVERY = 5


@dataclass
class SessionStats:
    frames: int = 0
    frames_with_people: int = 0
    observations: int = 0
    requests: int = 0
    granted: int = 0
    rejected: int = 0
    extensions_ms: int = 0
    ack_rtts_s: list[float] = field(default_factory=list)
    decision_latencies_s: list[float] = field(default_factory=list)
    person_inference_s: list[float] = field(default_factory=list)
    vehicle_inference_s: list[float] = field(default_factory=list)
    duration_s: float = 0.0
    safety_counts: dict[str, int] = field(default_factory=dict)
    safety: dict = field(default_factory=dict)
    vlm: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "frames": self.frames,
            "frames_with_people": self.frames_with_people,
            "observations": self.observations,
            "requests": self.requests,
            "granted": self.granted,
            "rejected": self.rejected,
            "extensions_ms": self.extensions_ms,
            "mean_ack_rtt_s": _mean(self.ack_rtts_s),
            "mean_decision_latency_s": _mean(self.decision_latencies_s),
            "mean_person_inference_s": _mean(self.person_inference_s),
            "mean_vehicle_inference_s": _mean(self.vehicle_inference_s),
            "duration_s": round(self.duration_s, 6),
            "fps": round(self.frames / self.duration_s, 2)
            if self.duration_s > 1e-6
            else None,
            "safety_counts": dict(self.safety_counts),
            "safety": dict(self.safety),
            "vlm": dict(self.vlm),
        }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


class CrossingSession:
    """Drives one run. Owns no policy logic; that lives in :mod:`policy`."""

    def __init__(
        self,
        cfg: Config,
        link: Link,
        source: FrameSource,
        perception: Perception | None = None,
        log: EventLog | None = None,
        dry_run: bool = False,
        vlm: VlmAdvisor | None = None,
    ) -> None:
        self.cfg = cfg
        self.link = link
        self.source = source
        self.perception = perception or Perception(cfg.perception)
        self.log = log
        self.dry_run = dry_run

        self.zone = cfg.zone()
        self.speeds = SpeedEstimator(min_samples=cfg.policy.min_speed_samples)
        self.stats = SessionStats()

        self._state: PhaseState | None = None
        self._state_received_at = 0.0
        self._last_ping = 0.0
        self._request_seq = 0
        self._sent_at: dict[str, float] = {}
        self._pending: dict[str, dict] = {}
        self._recovered: set[str] = set()
        self._asked: dict[int, set[int]] = {}
        self._first_seen: dict[int, float] = {}
        self._last_seen: dict[int, float] = {}
        self._logged_phase: tuple[int, str] | None = None
        #: approaching | crossing | cleared | left, per track.
        self._track_state: dict[int, str] = {}
        self._last_forward: dict[int, float] = {}
        #: Pedestrians inside the crosswalk on the most recent frame; for the dashboard.
        self.last_in_zone = 0
        self.last_decision: Decision | None = None
        self.last_snapshots: list[dict] = []

        # -- road-safety advisory layer (never writes to the signal link) --- #
        self.night = False
        self.last_vehicles: list = []
        self.last_vehicle_speeds: dict[int, float] = {}
        self._pending_safety: list[dict] = []
        self._last_safety_error: str | None = None
        self._vehicle_error_logged: str | None = None
        self._cached_vehicles: list = []
        self._vehicles_seen = False
        self.safety: SafetyMonitor | None = None
        self.vlm: VlmAdvisor | None = vlm
        self._last_vlm_at = -1e18
        if self.vlm is None and cfg.vlm.enabled:
            self.vlm = VlmAdvisor(cfg.vlm)
        if cfg.safety.enabled:
            dispatcher = None
            if cfg.safety.alert_webhook_url:
                dispatcher = AlertDispatcher(
                    cfg.safety.alert_webhook_url, cfg.safety.alert_webhook_timeout_s
                )
            tag = log.path.stem if log is not None else time.strftime("session-%Y%m%d-%H%M%S")
            self.safety = SafetyMonitor(
                cfg.safety,
                self.zone,
                emit=self._emit_safety,
                evidence_dir=cfg.safety.evidence_dir,
                session_tag=tag,
                dispatcher=dispatcher,
                vehicle_frame_interval_s=1.0 / max(
                    1.0, 15.0 / max(cfg.perception.vehicle_every_n_frames, 1)
                ),
            )

    # -- road-safety advisory layer --------------------------------------- #

    def _emit_safety(self, kind: str, event: dict) -> None:
        self.stats.safety_counts[kind] = self.stats.safety_counts.get(kind, 0) + 1
        self._pending_safety.append({"kind": kind, **event})
        if self.log:
            self.log.write("safety", kind=kind, **event)

    def _emit_safety_error(self, where: str, error: Exception) -> None:
        self._emit_safety(
            "safety_error",
            {
                "severity": "warning",
                "message": f"safety layer error ({where}): {error}",
                "where": where,
                "error": str(error),
            },
        )

    def _guard_safety(self, where: str, fn, *args, **kwargs):
        """Run an advisory safety step without letting it stop the crossing loop."""
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # advisory layer is isolated from control
            self._emit_safety_error(where, exc)
            return None

    def _detect_vehicles(self, image) -> list:
        if self.safety is None:
            return []
        process = getattr(self.perception, "process_vehicles", None)
        if not callable(process):
            return []
        started = time.monotonic()
        try:
            vehicles = self._guard_safety("vehicles", process, image)
        finally:
            self.stats.vehicle_inference_s.append(time.monotonic() - started)
        vehicles = list(vehicles or [])
        error = getattr(self.perception, "vehicle_error", None)
        if error and error != self._vehicle_error_logged:
            self._vehicle_error_logged = str(error)
            payload = {
                "severity": "info",
                "message": f"vehicle detector unavailable: {error}",
                "error": str(error),
            }
            self._emit_safety("vehicle_detector_unavailable", payload)
        return vehicles

    # -- firmware state -------------------------------------------------- #

    def current_state(self, now: float) -> PhaseState | None:
        """Last known phase, with the deadline projected forward to *now*."""
        if self._state is None:
            return None
        elapsed_ms = (now - self._state_received_at) * 1000.0
        projected = max(self._state.end_in_ms - elapsed_ms, 0)
        return replace(self._state, end_in_ms=int(projected))

    def _absorb(self, messages: list, now: float) -> None:
        for message in messages:
            if isinstance(message, PhaseState):
                self._state = message
                self._state_received_at = message.received_at
            elif isinstance(message, Ack):
                sent_at = self._sent_at.pop(message.id, now)
                rtt = now - sent_at
                self._pending.pop(message.id, None)
                if message.id in self._recovered:
                    # Already accounted for from state.grants when the ack was late.
                    self._recovered.discard(message.id)
                    continue
                self.stats.ack_rtts_s.append(rtt)
                if message.ok:
                    self.stats.granted += 1
                    self.stats.extensions_ms += message.granted_ms
                else:
                    self.stats.rejected += 1
                if self.log:
                    self.log.write(
                        "ack",
                        id=message.id,
                        ok=message.ok,
                        granted_ms=message.granted_ms,
                        end_in_ms=message.end_in_ms,
                        reason=message.reason,
                        rtt_s=round(rtt, 4),
                    )
            elif isinstance(message, Hello) and self.log:
                self.log.write(
                    "hello",
                    fw=message.fw,
                    max_grants=message.limits.max_grants,
                    want_ms_cap=message.limits.want_ms_cap,
                    min_close_ms=message.limits.min_close_ms,
                )

    # -- pedestrians ------------------------------------------------------ #

    def _pedestrians(
        self, observations: list[PersonObservation], now: float
    ) -> tuple[list[Pedestrian], list[dict]]:
        pedestrians: list[Pedestrian] = []
        snapshots: list[dict] = []

        for obs in observations:
            self._first_seen.setdefault(obs.track_id, now)
            self._last_seen[obs.track_id] = now
            inside = self.zone.contains(*obs.foot_xy)
            previous_state = self._track_state.get(obs.track_id, "approaching")
            if inside:
                new_state = "crossing"
            elif previous_state == "crossing":
                last_forward = self._last_forward.get(obs.track_id, 0.0)
                new_state = "cleared" if last_forward <= 1.0 else "left"
            elif previous_state in ("cleared", "left"):
                new_state = previous_state
            else:
                new_state = "approaching"
            if new_state != previous_state:
                self._track_state[obs.track_id] = new_state
                if self.log:
                    self.log.write(
                        "track_state",
                        track_id=obs.track_id,
                        previous=previous_state,
                        state=new_state,
                    )
            if not inside:
                continue
            ground = self.zone.ground_of(*obs.foot_xy)
            self.speeds.update(obs.track_id, now, ground)
            forward = self.zone.ground.forward_metres(ground)
            self._last_forward[obs.track_id] = forward
            speed = self.speeds.speed(obs.track_id)
            hesitating = self.speeds.hesitating(obs.track_id, now)
            pedestrians.append(
                Pedestrian(
                    track_id=obs.track_id,
                    forward_m=forward,
                    speed_mps=speed,
                    confidence=obs.confidence,
                    mobility_hint=obs.mobility_hint,
                    lateral_m=ground[0],
                    hesitating=hesitating,
                )
            )
            snapshots.append(
                {
                    "id": obs.track_id,
                    "fwd_m": round(forward, 3),
                    "lateral_m": round(ground[0], 3),
                    "v_mps": None if speed is None else round(speed, 3),
                    "conf": round(obs.confidence, 3),
                    "state": "crossing",
                    "hesitating": hesitating,
                    "hint": obs.mobility_hint,
                }
            )
        return pedestrians, snapshots

    def _prune(self, now: float) -> None:
        stale = [tid for tid, seen in self._last_seen.items() if now - seen > 5.0]
        for tid in stale:
            self.speeds.forget(tid)
            self._first_seen.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._track_state.pop(tid, None)
            self._last_forward.pop(tid, None)

    # -- decision --------------------------------------------------------- #

    def _decide(
        self, state: PhaseState | None, pedestrians: list[Pedestrian], night: bool = False
    ) -> Decision:
        if state is None:
            return Decision(False, 0, "no firmware state")
        asked = self._asked.setdefault(state.cycle, set())
        return decide(state, pedestrians, self.cfg.policy, frozenset(asked), night=night)

    def _service_pending(self, state: PhaseState | None, now: float) -> None:
        """Recover or retry requests whose ack has not arrived.

        Before retrying, check the firmware's own ``grants`` counter: if it moved,
        the request *was* applied and only the ack was lost, so resending would
        burn a second grant. Retrying is therefore safe without firmware changes.
        """
        if not self._pending:
            return
        for request_id, pending in list(self._pending.items()):
            if state is None:
                if now - pending["sent_at"] > self.cfg.link.ack_timeout_s * 2:
                    self._pending.pop(request_id, None)
                continue
            if state.cycle != pending["cycle"]:
                self._pending.pop(request_id, None)
                continue
            if state.grants > pending["grants_at_send"]:
                self._pending.pop(request_id, None)
                self._recovered.add(request_id)
                self.stats.granted += 1
                self.stats.extensions_ms += pending["want_ms"]
                if self.log:
                    self.log.write(
                        "recovered",
                        id=request_id,
                        cycle=pending["cycle"],
                        granted_ms=pending["want_ms"],
                        reason="ack lost; state grants advanced",
                    )
                continue
            if now - pending["sent_at"] < self.cfg.link.ack_timeout_s:
                continue
            if pending["attempts"] >= self.cfg.link.max_request_attempts:
                self._pending.pop(request_id, None)
                if self.log:
                    self.log.write(
                        "request_failed",
                        id=request_id,
                        cycle=pending["cycle"],
                        attempts=pending["attempts"],
                    )
                continue
            if not state.is_pedestrian_phase or state.end_in_ms <= self.cfg.policy.min_request_lead_s * 1000.0:
                self._pending.pop(request_id, None)
                continue
            pending["attempts"] += 1
            pending["sent_at"] = time.monotonic()
            self._sent_at[request_id] = pending["sent_at"]
            if self.log:
                self.log.write(
                    "retry", id=request_id, cycle=pending["cycle"], attempt=pending["attempts"]
                )
            try:
                self.link.send(
                    Extend(
                        id=request_id,
                        cycle=pending["cycle"],
                        want_ms=pending["want_ms"],
                        reason=pending["reason"],
                    )
                )
            except LinkError:
                self._state = None

    def _log_phase_change(self, state: PhaseState) -> None:
        if self.log is None:
            return
        key = (state.cycle, state.phase)
        if key != self._logged_phase:
            self._logged_phase = key
            self.log.write(
                "phase",
                cycle=state.cycle,
                phase=state.phase,
                end_in_ms=state.end_in_ms,
                ext_ms=state.ext_ms,
                grants=state.grants,
            )

    # -- main loop -------------------------------------------------------- #

    def run(self, max_frames: int | None = None, on_frame=None) -> SessionStats:
        run_started = time.perf_counter()
        try:
            self.link.open()
        except LinkError as exc:
            if self.log:
                self.log.write("link_error", msg=str(exc))
                self.log.close()
            raise

        if self.log:
            self.log.write(
                "run",
                camera=self.cfg.camera.source,
                transport=self.cfg.link.transport,
                dry_run=self.dry_run,
                policy=dict(self.cfg.policy.__dict__),
                crossing_length_m=self.cfg.calibration.crossing_length_m,
                speed_limit_kmh=self.cfg.safety.speed_limit_kmh,
                speed_tolerance_kmh=self.cfg.safety.speed_tolerance_kmh,
                vehicle_model=self.cfg.perception.vehicle_model,
                vehicle_every_n_frames=self.cfg.perception.vehicle_every_n_frames,
                vlm_model=None if self.vlm is None else self.cfg.vlm.model,
            )

        try:
            while max_frames is None or self.stats.frames < max_frames:
                frame = self.source.read()
                if frame is None:
                    if not self._reconnect_source():
                        break
                    continue
                self._step(frame, on_frame)
        finally:
            self.stats.duration_s = max(time.perf_counter() - run_started, 1e-9)
            if self.vlm is not None:
                # Drain any in-flight inference before closing the worker
                for item in self.vlm.drain():
                    self._emit_safety(str(item.get("kind", "vlm_advisory")), item)
                self.stats.vlm = self.vlm.status()
                self.vlm.close()
            if self.safety is not None:
                self.stats.safety = self.safety.summary()
                self.safety.close()
            self.source.close()
            self.link.close()
            if self.log:
                self.log.write("end", **self.stats.summary())
                self.log.close()
        return self.stats

    def _reconnect_source(self) -> bool:
        """Reopen a dropped live camera; files and stubs end the run normally.

        For the ESP32 MJPEG stream a WiFi hiccup normally closes the socket; the
        session keeps the signal link (HTTP polling recovers on its own) and waits
        for the camera to answer again instead of exiting the demo.
        """
        camera = self.cfg.camera
        if camera.source not in ("esp32", "webcam") or camera.reconnect_s < 0:
            return False
        if getattr(self.source, "name", None) != camera.source:
            return False
        delay = max(float(camera.reconnect_s), 0.05)
        if self.log:
            self.log.write("reconnect", camera=camera.source, delay_s=delay)
        time.sleep(delay)
        try:
            replacement = open_source(camera)
        except Exception as exc:  # camera still unreachable; retry next loop
            if self.log:
                self.log.write("reconnect_failed", camera=camera.source, error=str(exc))
            return True
        try:
            self.source.close()
        except Exception:
            pass
        self.source = replacement
        if self.log:
            self.log.write("reconnected", camera=camera.source)
        return True

    def _step(self, frame: Frame, on_frame=None) -> None:
        frame_started = time.monotonic()
        # Cheap light check first so the policy and perception know it is night
        # before this frame's decision; wrapped because safety is advisory only.
        night = self.night
        if self.safety is not None:
            result = self._guard_safety(
                "observe_light", self.safety.observe_light, frame.image, frame_started
            )
            if result is not None:
                night = bool(result)
        self.night = night
        set_night = getattr(self.perception, "set_night_mode", None)
        if callable(set_night):
            self._guard_safety("set_night_mode", set_night, night)
        inference_started = time.monotonic()
        observations = self.perception.process(frame.image)
        perception_done = time.monotonic()
        self.stats.person_inference_s.append(perception_done - inference_started)

        self.stats.frames += 1
        self.stats.observations += len(observations)
        if observations:
            self.stats.frames_with_people += 1

        now = perception_done
        pedestrians, snapshots = self._pedestrians(observations, now)
        self.last_in_zone = len(pedestrians)
        self._prune(now)

        try:
            self._absorb(self.link.poll(), now)
        except LinkError:
            self._state = None

        if now - self._last_ping >= self.cfg.link.ping_interval_s:
            try:
                self.link.send(Ping(id=f"p{int(now * 1000)}"))
                self._last_ping = now
            except LinkError:
                self._state = None

        state = self.current_state(now)
        self._service_pending(state, now)
        state = self.current_state(now)
        decision = self._decide(state, pedestrians, night=night)
        self.stats.decision_latencies_s.append(time.monotonic() - frame_started)
        self.last_decision = decision
        self.last_snapshots = snapshots

        if state is not None:
            self._log_phase_change(state)

        if decision.request and state is not None:
            self._issue_request(state, decision, now, frame_started)

        # Advisory safety analysis runs after the timing decision so a slow
        # vehicle detector can never delay an extension request. It never sends
        # anything on the signal link.
        vehicles: list = []
        vehicle_snapshots: list[dict] = []
        safety_now = time.monotonic()
        if self.safety is not None:
            cadence = max(int(self.cfg.perception.vehicle_every_n_frames), 1)
            fresh = (
                cadence == 1
                or not self._vehicles_seen
                or (self.stats.frames - 1) % cadence == 0
            )
            if fresh:
                vehicles = self._detect_vehicles(frame.image)
                self._cached_vehicles = vehicles
                self._vehicles_seen = True
            else:
                vehicles = self._cached_vehicles
            self.last_vehicles = vehicles
            result = self._guard_safety(
                "analyze",
                self.safety.analyze,
                frame.image,
                observations,
                vehicles,
                state,
                pedestrians,
                safety_now,
                update_vehicles=fresh,
            )
            vehicle_snapshots = list(result or [])
            self.last_vehicle_speeds = dict(self.safety.vehicle_speeds)

        # Optional VLM notes: drain worker results on the main thread, then submit
        # the latest frame for a triggered or periodic note. Never awaited here.
        if self.vlm is not None:
            for item in self.vlm.drain():
                kind = str(item.get("kind", "vlm_advisory"))
                payload = {k: v for k, v in item.items() if k != "kind"}
                self._emit_safety(kind, payload)
            triggers = set(self.cfg.vlm.trigger_kinds)
            triggered = [
                e.get("kind")
                for e in self._pending_safety
                if e.get("kind") in triggers
            ]
            if triggered:
                if self.vlm.submit(frame.image, reason=str(triggered[-1])):
                    self._last_vlm_at = safety_now
            elif (
                self.cfg.vlm.interval_s > 0
                and safety_now - self._last_vlm_at >= self.cfg.vlm.interval_s
            ):
                if self.vlm.submit(frame.image, reason="periodic"):
                    self._last_vlm_at = safety_now

        if self.log and self.stats.frames % TRACK_LOG_EVERY == 0:
            self.log.write(
                "tracks",
                in_zone=snapshots,
                phase=None if state is None else state.phase,
                cycle=None if state is None else state.cycle,
                night=night,
            )
            if self.safety is not None:
                self.log.write(
                    "vehicles",
                    vehicles=vehicle_snapshots,
                    phase=None if state is None else state.phase,
                    cycle=None if state is None else state.cycle,
                )

        safety_events = self._pending_safety
        self._pending_safety = []
        if on_frame is not None:
            on_frame(
                {
                    "frame": frame.image,
                    "observations": observations,
                    "state": state,
                    "decision": decision,
                    "snapshots": snapshots,
                    "vehicles": vehicles,
                    "vehicle_speeds": dict(self.last_vehicle_speeds),
                    "night": night,
                    "emergency": bool(
                        self.safety is not None and self.safety.emergency_active(safety_now)
                    ),
                    "safety_events": safety_events,
                }
            )

    def _issue_request(
        self, state: PhaseState, decision: Decision, now: float, frame_started: float
    ) -> None:
        """Record the decision and, unless dry-running, ask the firmware."""
        self._asked.setdefault(state.cycle, set()).update(decision.at_risk)
        self.stats.requests += 1
        request_id = f"{state.cycle}:{self._request_seq}"
        self._request_seq += 1

        worst = decision.at_risk[0]
        if self.log:
            self.log.write(
                "decision",
                id=request_id,
                cycle=state.cycle,
                phase=state.phase,
                remaining_s=round(state.end_in_s, 3),
                want_ms=decision.want_ms,
                at_risk=list(decision.at_risk),
                worst_track=worst,
                required_s=round(decision.required_s.get(worst, 0.0), 3),
                track_age_s=round(now - self._first_seen.get(worst, now), 3),
                decision_latency_s=round(time.monotonic() - frame_started, 4),
                dry_run=self.dry_run,
                reason=decision.reason,
            )

        if self.dry_run:
            return

        self._sent_at[request_id] = time.monotonic()
        self._pending[request_id] = {
            "cycle": state.cycle,
            "sent_at": self._sent_at[request_id],
            "want_ms": decision.want_ms,
            "reason": decision.reason,
            "attempts": 1,
            "grants_at_send": state.grants,
        }
        try:
            self.link.send(
                Extend(
                    id=request_id,
                    cycle=state.cycle,
                    want_ms=decision.want_ms,
                    reason=decision.reason,
                )
            )
        except LinkError:
            self._state = None
