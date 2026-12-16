"""Road-safety advisory layer: vehicles, night mode, conflicts and evidence.

Everything here is **advisory and evidence-producing**. Nothing in this module can
change the signal: the only control path is still ``protocol.Extend``, clamped by the
ESP32. That separation is deliberate. Camera detection is probabilistic, so it may
inform people and collect reviewable evidence; it must never directly command a
traffic signal, and it must never identify or accuse a person.

Capabilities
------------
* vehicle detection comes from the optional YOLOv8 COCO detector in
  :mod:`adaptive_crossing.perception`; this module estimates ground speed,
  overspeed against a configured limit, harsh braking and stopped-vehicle events
* vehicle/pedestrian conflict and time-to-collision near-miss alerts
* pedestrian-down heuristic from pose keypoints
* low-light / night mode (hysteresis on frame luma); the controller passes the
  flag to the policy, which only asks *earlier*, never later
* flashing red+blue beacon alert combined with a vehicle observation as an
  advisory emergency-vehicle indicator
* each alert can save a JPEG evidence frame with its SHA-256 in the event log;
  an optional operator-configured webhook sends structured metadata (never images)
  with ``review_required: true``

Explicit non-goals: facial recognition, identity inference, automated "criminal
activity" suspicion, automatic fines or police complaints. Speed is a camera
estimate on a tape-measured ground plane, not radar/lidar metrology.
"""

from __future__ import annotations

import hashlib
import json
import queue
import re
import threading
import time
import urllib.request
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .zone import CrosswalkZone

#: Kinds that carry an evidence frame by default. Night transitions are log-only.
EVIDENCE_KINDS = frozenset(
    {
        "overspeed",
        "conflict",
        "near_miss",
        "harsh_brake",
        "possible_incident",
        "pedestrian_down",
        "emergency_vehicle",
    }
)


def describe_safety_event(event: dict) -> str:
    """One-line text for the dashboard event feed / CLI summaries."""
    kind = str(event.get("kind", "safety"))
    message = str(event.get("message", ""))
    return f"{kind}: {message}" if message else kind


@dataclass(frozen=True)
class SafetyConfig:
    enabled: bool = True

    # -- vehicle speed / overspeed -------------------------------------------------
    speed_limit_kmh: float = 30.0
    speed_tolerance_kmh: float = 5.0
    overspeed_min_samples: int = 5
    vehicle_velocity_window_s: float = 0.4
    vehicle_min_samples: int = 3
    decel_window_s: float = 0.6
    harsh_brake_mps2: float = 4.0
    stopped_vehicle_s: float = 1.5

    # -- conflicts / near misses / falls -----------------------------------------
    near_miss_ttc_s: float = 2.0
    near_miss_min_speed_mps: float = 2.0
    near_miss_max_distance_m: float = 8.0
    near_miss_cooldown_s: float = 4.0
    fall_min_frames: int = 2
    fall_cooldown_s: float = 10.0

    # -- night mode ---------------------------------------------------------------
    night_luma_threshold: float = 55.0
    night_exit_luma: float = 75.0

    # -- emergency vehicle beacon (advisory) -------------------------------------
    emergency_flash_window_s: float = 2.5
    emergency_min_flashes: int = 2
    emergency_require_vehicle: bool = True
    emergency_cooldown_s: float = 20.0

    # -- evidence / authorised alerting ------------------------------------------
    event_cooldown_s: float = 3.0
    evidence_dir: str = "runs/evidence"
    save_evidence_frames: bool = True
    alert_webhook_url: str | None = None
    alert_webhook_timeout_s: float = 2.0
    alert_on: tuple[str, ...] = (
        "overspeed",
        "conflict",
        "near_miss",
        "possible_incident",
        "pedestrian_down",
        "emergency_vehicle",
    )


@dataclass(frozen=True)
class VehicleMotion:
    track_id: int
    position: tuple[float, float]
    speed_mps: float | None
    velocity_mps: tuple[float, float] | None
    decel_mps2: float | None


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #


def frame_luma(image: np.ndarray) -> float:
    """Mean luma of a downsampled frame, cheap enough for every frame."""
    small = image[::4, ::4].astype(np.float32)
    if small.ndim == 3:
        if small.shape[2] >= 3:
            # OpenCV images are BGR.
            return float(
                np.mean(0.114 * small[..., 0] + 0.587 * small[..., 1] + 0.299 * small[..., 2])
            )
        small = small[..., 0]
    return float(np.mean(small))


def beacon_flags(
    image: np.ndarray, min_fraction: float = 0.0008, min_pixels: int = 8
) -> tuple[bool, bool]:
    """Detect saturated red and blue light patches (raw colour, not flashes yet)."""
    small = image[::4, ::4]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype(np.int16)
    sat = hsv[..., 1]
    val = hsv[..., 2]
    red = ((hue <= 10) | (hue >= 170)) & (sat >= 120) & (val >= 140)
    blue = (hue >= 100) & (hue <= 135) & (sat >= 100) & (val >= 120)
    needed = max(min_pixels, int(hue.size * min_fraction))
    return int(red.sum()) >= needed, int(blue.sum()) >= needed


def person_down(bbox: tuple[float, float, float, float], keypoints: np.ndarray | None) -> bool:
    """Pose heuristic for a person lying down: horizontal torso in a wide box.

    Requires all four shoulder/hip keypoints with usable confidence so a single
    stray keypoint cannot flip the result. It is a screening cue, not a medical
    or diagnostic conclusion.
    """
    if keypoints is None or len(keypoints) < 17:
        return False
    needed = (5, 6, 11, 12)
    points: dict[int, tuple[float, float]] = {}
    for idx in needed:
        x, y, conf = keypoints[idx][:3]
        if conf >= 0.3 and not (x == 0.0 and y == 0.0):
            points[idx] = (float(x), float(y))
    if len(points) != 4:
        return False
    sx = (points[5][0] + points[6][0]) / 2.0
    sy = (points[5][1] + points[6][1]) / 2.0
    hx = (points[11][0] + points[12][0]) / 2.0
    hy = (points[11][1] + points[12][1]) / 2.0
    horizontal = abs(hx - sx)
    vertical = abs(hy - sy)
    width = max(float(bbox[2]) - float(bbox[0]), 0.0)
    height = max(float(bbox[3]) - float(bbox[1]), 0.0)
    if height <= 0.0:
        return False
    return horizontal >= 1.2 * max(vertical, 1.0) and width >= 1.05 * height


def save_evidence_frame(
    image: np.ndarray,
    evidence_dir: str | Path,
    session_tag: str,
    seq: int,
    kind: str,
    quality: int = 80,
) -> dict:
    """Write an evidence JPEG and return its filename + SHA-256 (or {} on failure)."""
    directory = Path(evidence_dir)
    directory.mkdir(parents=True, exist_ok=True)
    safe_kind = re.sub(r"[^A-Za-z0-9_-]+", "_", kind)[:32] or "event"
    name = f"{session_tag}-{seq:05d}-{safe_kind}.jpg"
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return {}
    data = buffer.tobytes()
    (directory / name).write_bytes(data)
    return {"evidence_file": name, "evidence_sha256": hashlib.sha256(data).hexdigest()}


# --------------------------------------------------------------------------- #
# Motion tracking / estimation
# --------------------------------------------------------------------------- #


def robust_velocity(
    samples: list[tuple[float, float, float]],
    now: float,
    window_s: float,
    min_samples: int,
) -> tuple[float, float] | None:
    """Median per-segment velocity vector (m/s) over a short window."""
    points = [s for s in samples if s[0] >= now - window_s]
    if len(points) < min_samples or points[-1][0] - points[0][0] < 0.05:
        return None
    vxs: list[float] = []
    vys: list[float] = []
    for (t0, x0, y0), (t1, x1, y1) in zip(points, points[1:]):
        dt = t1 - t0
        if dt <= 1e-3:
            continue
        vxs.append((x1 - x0) / dt)
        vys.append((y1 - y0) / dt)
    if not vxs:
        return None
    return float(np.median(vxs)), float(np.median(vys))


class VehicleTracker:
    """Ground-plane tracker for vehicle observations; speed and deceleration."""

    def __init__(
        self,
        min_samples: int = 3,
        window_s: float = 0.4,
        decel_window_s: float = 0.6,
    ) -> None:
        self.min_samples = max(int(min_samples), 2)
        self.window_s = float(window_s)
        self.decel_window_s = float(decel_window_s)
        self._samples: dict[int, deque[tuple[float, float, float]]] = defaultdict(
            lambda: deque(maxlen=180)
        )
        self._speeds: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=180)
        )
        self._last: dict[int, tuple[float, float]] = {}
        self._seen: dict[int, float] = {}

    def update(self, track_id: int, now: float, ground: tuple[float, float]) -> VehicleMotion:
        samples = self._samples[track_id]
        samples.append((now, float(ground[0]), float(ground[1])))
        self._last[track_id] = (float(ground[0]), float(ground[1]))
        self._seen[track_id] = now
        # Keep a small tail beyond the velocity window so a boundary segment is usable.
        cutoff = now - max(self.window_s, 1.0) * 2.0
        while len(samples) > 2 and samples[0][0] < cutoff:
            samples.popleft()

        velocity = robust_velocity(list(samples), now, self.window_s, self.min_samples)
        speed = None if velocity is None else float(np.hypot(velocity[0], velocity[1]))
        if speed is not None:
            speeds = self._speeds[track_id]
            speeds.append((now, speed))
            while len(speeds) > 2 and speeds[0][0] < now - self.decel_window_s:
                speeds.popleft()

        decel = None
        recent = list(self._speeds.get(track_id, ()))
        if len(recent) >= 2:
            t0, s0 = recent[0]
            t1, s1 = recent[-1]
            if t1 - t0 >= 0.08:
                decel = (s1 - s0) / (t1 - t0)
        return VehicleMotion(
            track_id=track_id,
            position=self._last[track_id],
            speed_mps=speed,
            velocity_mps=velocity,
            decel_mps2=decel,
        )

    def position(self, track_id: int) -> tuple[float, float] | None:
        return self._last.get(track_id)

    def prune(self, now: float, stale_s: float = 5.0) -> list[int]:
        stale = [tid for tid, seen in self._seen.items() if now - seen > stale_s]
        for tid in stale:
            self._samples.pop(tid, None)
            self._speeds.pop(tid, None)
            self._last.pop(tid, None)
            self._seen.pop(tid, None)
        return stale


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #


class NightDetector:
    """Low-light state with hysteresis so dusk flicker does not flap policy."""

    def __init__(self, enter_luma: float = 55.0, exit_luma: float = 75.0) -> None:
        self.enter_luma = float(enter_luma)
        self.exit_luma = float(max(exit_luma, enter_luma))
        self.is_night = False
        self.last_luma: float | None = None

    def update(self, image: np.ndarray) -> tuple[bool, bool, float]:
        luma = frame_luma(image)
        self.last_luma = luma
        was = self.is_night
        if not self.is_night and luma < self.enter_luma:
            self.is_night = True
        elif self.is_night and luma > self.exit_luma:
            self.is_night = False
        return self.is_night, self.is_night != was, luma


class EmergencyBeaconDetector:
    """Flashing red+blue light heuristic; advisory emergency-vehicle indicator."""

    def __init__(self, cfg: SafetyConfig) -> None:
        self.cfg = cfg
        self._red_on = False
        self._blue_on = False
        self._red_flashes: deque[float] = deque()
        self._blue_flashes: deque[float] = deque()
        self._last_alert = -1e18
        self._active_until = -1e18

    def update(self, image: np.ndarray, now: float, vehicle_present: bool) -> bool:
        red, blue = beacon_flags(image)
        if red and not self._red_on:
            self._red_flashes.append(now)
        if blue and not self._blue_on:
            self._blue_flashes.append(now)
        self._red_on, self._blue_on = red, blue
        cutoff = now - self.cfg.emergency_flash_window_s
        while self._red_flashes and self._red_flashes[0] < cutoff:
            self._red_flashes.popleft()
        while self._blue_flashes and self._blue_flashes[0] < cutoff:
            self._blue_flashes.popleft()
        if self.cfg.emergency_require_vehicle and not vehicle_present:
            return False
        needed = max(int(self.cfg.emergency_min_flashes), 1)
        if (
            len(self._red_flashes) >= needed
            and len(self._blue_flashes) >= needed
            and now - self._last_alert >= self.cfg.emergency_cooldown_s
        ):
            self._last_alert = now
            self._active_until = now + self.cfg.emergency_cooldown_s
            return True
        return False

    def active(self, now: float) -> bool:
        return now < self._active_until


# --------------------------------------------------------------------------- #
# Alert webhook (optional, authorised endpoint, metadata only)
# --------------------------------------------------------------------------- #


def build_alert_payload(kind: str, event: dict, speed_limit_kmh: float) -> dict:
    return {
        "schema": "adaptive-crossing-alert-v1",
        "kind": kind,
        "severity": event.get("severity", "warning"),
        "message": event.get("message", ""),
        "speed_limit_kmh": speed_limit_kmh,
        "event": event,
        "evidence": {
            "file": event.get("evidence_file"),
            "sha256": event.get("evidence_sha256"),
        },
        "review_required": True,
        "notice": (
            "Camera-based advisory estimate from a prototype crossing system; "
            "not a calibrated enforcement measurement and contains no identity "
            "inference. Human review is required before any action."
        ),
    }


def _post_json(url: str, payload: dict, timeout_s: float) -> None:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "User-Agent": "adaptive-crossing-safety/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        response.read()


class AlertDispatcher:
    """Best-effort background webhook sender; never blocks the crossing loop."""

    def __init__(self, url: str, timeout_s: float = 2.0, sender=None) -> None:
        self.url = url
        self.timeout_s = float(timeout_s)
        self._sender = sender or _post_json
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._closed = False

    def _ensure(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._sender(self.url, item, self.timeout_s)
            except Exception:
                # Best effort: an unreachable alert endpoint must not affect the
                # local session or the signal controller.
                continue

    def send(self, payload: dict) -> None:
        if self._closed:
            return
        self._ensure()
        self._queue.put(dict(payload))

    def close(self, timeout: float = 1.0) -> None:
        if self._closed:
            return
        self._closed = True
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout)
        self._thread = None


# --------------------------------------------------------------------------- #
# Monitor
# --------------------------------------------------------------------------- #


class SafetyMonitor:
    """Per-frame advisory analysis fed the same frames as the crossing policy."""

    def __init__(
        self,
        cfg: SafetyConfig,
        zone: CrosswalkZone,
        emit=None,
        evidence_dir: str | Path | None = None,
        session_tag: str | None = None,
        dispatcher: AlertDispatcher | None = None,
        vehicle_frame_interval_s: float = 0.067,
    ) -> None:
        self.cfg = cfg
        self.zone = zone
        self._emit = emit
        self.evidence_dir = Path(evidence_dir if evidence_dir is not None else cfg.evidence_dir)
        tag = session_tag or time.strftime("session-%Y%m%d-%H%M%S")
        self.session_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)[:64] or "session"
        self.dispatcher = dispatcher

        self.night_detector = NightDetector(cfg.night_luma_threshold, cfg.night_exit_luma)
        self.beacon_detector = EmergencyBeaconDetector(cfg)
        self.tracker = VehicleTracker(
            min_samples=max(int(cfg.vehicle_min_samples), 2),
            window_s=max(cfg.vehicle_velocity_window_s, vehicle_frame_interval_s * 3),
            decel_window_s=max(cfg.decel_window_s, vehicle_frame_interval_s * 6),
        )

        self.night = False
        self.vehicle_speeds: dict[int, float] = {}
        self.max_speed_kmh: float | None = None
        self.counts: Counter = Counter()
        self.night_frames = 0
        self.vehicle_observations = 0
        self._seq = 0
        self._cooldowns: dict[tuple, float] = {}
        self._overspeed_streak: dict[int, int] = defaultdict(int)
        self._in_crossing: set[int] = set()
        self._stopped_since: dict[int, float] = {}
        self._stopped_reported: set[int] = set()
        self._fall_streak: dict[int, int] = defaultdict(int)
        self._last_vehicle_classes: dict[int, str] = {}
        self._last_vehicle_snapshots: list[dict] = []

    def close(self) -> None:
        if self.dispatcher is not None:
            try:
                self.dispatcher.close()
            except Exception:
                pass

    # -- event recording -------------------------------------------------- #

    def _record(
        self,
        kind: str,
        now: float,
        image: np.ndarray | None,
        *,
        cooldown_key=None,
        cooldown_s: float = 0.0,
        severity: str = "warning",
        message: str = "",
        save_evidence: bool | None = None,
        **fields,
    ) -> dict | None:
        if cooldown_s > 0.0:
            key = (kind, cooldown_key)
            last = self._cooldowns.get(key)
            if last is not None and now - last < cooldown_s:
                return None
            self._cooldowns[key] = now
        event: dict = {"severity": severity, "message": message}
        event.update(fields)
        wants_evidence = kind in EVIDENCE_KINDS if save_evidence is None else save_evidence
        if image is not None and wants_evidence and self.cfg.save_evidence_frames:
            seq = self._seq
            self._seq += 1
            try:
                evidence = save_evidence_frame(
                    image, self.evidence_dir, self.session_tag, seq, kind
                )
            except Exception:
                evidence = {}
            event.update(evidence)
        self.counts[kind] += 1
        if self._emit is not None:
            self._emit(kind, event)
        if (
            self.dispatcher is not None
            and kind in tuple(self.cfg.alert_on)
        ):
            self.dispatcher.send(build_alert_payload(kind, event, self.cfg.speed_limit_kmh))
        return event

    # -- light / night ---------------------------------------------------- #

    def observe_light(self, image: np.ndarray, now: float) -> bool:
        night, changed, luma = self.night_detector.update(image)
        self.night = night
        if night:
            self.night_frames += 1
        if changed:
            self._record(
                "night_mode",
                now,
                None,
                cooldown_s=0.0,
                severity="info",
                message=(
                    "night mode on: low light, earlier extension requests"
                    if night
                    else "night mode off: daylight"
                ),
                on=night,
                luma=round(luma, 1),
                threshold=self.cfg.night_luma_threshold if night else self.cfg.night_exit_luma,
                save_evidence=False,
            )
        return night

    def emergency_active(self, now: float) -> bool:
        return self.beacon_detector.active(now)

    # -- per-frame analysis ----------------------------------------------- #

    def analyze(
        self,
        image: np.ndarray,
        observations: list,
        vehicles: list,
        state,
        pedestrians: list,
        now: float,
        update_vehicles: bool = True,
    ) -> list[dict]:
        """Analyse vehicles, conflicts, falls and beacons; return vehicle snapshots.

        ``update_vehicles=False`` reuses the previous vehicle boxes (the controller
        runs the second detector every Nth frame) while still checking pedestrian
        falls and the beacon cue on every frame.
        """
        if not self.cfg.enabled:
            return []
        if not update_vehicles:
            self._analyze_pedestrians_and_beacon(
                image, observations, vehicles, state, pedestrians, now
            )
            return list(self._last_vehicle_snapshots)
        snapshots: list[dict] = []
        self.vehicle_speeds = {}
        phase = None if state is None else getattr(state, "phase", None)
        cycle = None if state is None else getattr(state, "cycle", None)
        ped_phase = bool(state is not None and state.is_pedestrian_phase)
        peds_present = len(pedestrians)

        # Keep only pedestrians actually in the crossing for conflict/fall logic.
        inside_peds = [obs for obs in observations if self.zone.contains(*obs.foot_xy)]

        # -- vehicles ------------------------------------------------------ #
        for vehicle in vehicles:
            tid = int(vehicle.track_id)
            ground = self.zone.ground_of(*vehicle.foot_xy)
            motion = self.tracker.update(tid, now, ground)
            speed = motion.speed_mps
            speed_kmh = None if speed is None else speed * 3.6
            self.vehicle_observations += 1
            self._last_vehicle_classes[tid] = str(vehicle.vehicle_class)
            if speed is not None:
                self.vehicle_speeds[tid] = speed
                if self.max_speed_kmh is None or speed_kmh > self.max_speed_kmh:
                    self.max_speed_kmh = float(speed_kmh)
            inside = self.zone.contains(*vehicle.foot_xy)
            was_inside = tid in self._in_crossing
            if inside:
                self._in_crossing.add(tid)
            else:
                self._in_crossing.discard(tid)

            snapshots.append(
                {
                    "id": tid,
                    "cls": str(vehicle.vehicle_class),
                    "x_m": round(float(ground[0]), 3),
                    "y_m": round(float(ground[1]), 3),
                    "v_mps": None if speed is None else round(float(speed), 3),
                    "v_kmh": None if speed_kmh is None else round(float(speed_kmh), 2),
                    "conf": round(float(vehicle.confidence), 3),
                    "in_crossing": inside,
                }
            )

            # Overspeed: sustained above limit + tolerance.
            if speed_kmh is not None:
                limit_plus = self.cfg.speed_limit_kmh + self.cfg.speed_tolerance_kmh
                if speed_kmh > limit_plus:
                    self._overspeed_streak[tid] += 1
                    if self._overspeed_streak[tid] == max(int(self.cfg.overspeed_min_samples), 1):
                        self._record(
                            "overspeed",
                            now,
                            image,
                            cooldown_key=tid,
                            cooldown_s=5.0,
                            severity="warning",
                            message=(
                                f"vehicle #{tid} estimated {speed_kmh:.0f} km/h "
                                f"(limit {self.cfg.speed_limit_kmh:.0f} km/h)"
                            ),
                            track_id=tid,
                            vehicle_class=str(vehicle.vehicle_class),
                            speed_kmh=round(float(speed_kmh), 1),
                            limit_kmh=float(self.cfg.speed_limit_kmh),
                            tolerance_kmh=float(self.cfg.speed_tolerance_kmh),
                            phase=phase,
                            cycle=cycle,
                            in_crossing=inside,
                        )
                else:
                    self._overspeed_streak[tid] = 0

            # Harsh braking (screening cue for conflict / incident).
            if (
                motion.decel_mps2 is not None
                and motion.decel_mps2 <= -abs(self.cfg.harsh_brake_mps2)
                and (speed is None or speed >= 0.5 or inside)
            ):
                self._record(
                    "harsh_brake",
                    now,
                    image,
                    cooldown_key=tid,
                    cooldown_s=self.cfg.event_cooldown_s,
                    severity="critical" if peds_present else "warning",
                    message=(
                        f"vehicle #{tid} braking hard "
                        f"({motion.decel_mps2:.1f} m/s^2)"
                    ),
                    track_id=tid,
                    vehicle_class=str(vehicle.vehicle_class),
                    speed_kmh=None if speed_kmh is None else round(float(speed_kmh), 1),
                    decel_mps2=round(float(motion.decel_mps2), 2),
                    phase=phase,
                    cycle=cycle,
                    in_crossing=inside,
                    peds_in_crossing=peds_present,
                )

            # Vehicle stationary inside the crossing.
            if inside and speed is not None and speed < 0.5:
                since = self._stopped_since.setdefault(tid, now)
                if (
                    tid not in self._stopped_reported
                    and now - since >= self.cfg.stopped_vehicle_s
                ):
                    self._stopped_reported.add(tid)
                    self._record(
                        "possible_incident",
                        now,
                        image,
                        cooldown_key=tid,
                        cooldown_s=5.0,
                        severity="critical",
                        message=(
                            f"vehicle #{tid} stationary inside crossing for "
                            f"{now - since:.1f}s"
                        ),
                        track_id=tid,
                        vehicle_class=str(vehicle.vehicle_class),
                        stopped_s=round(now - since, 2),
                        phase=phase,
                        cycle=cycle,
                        in_crossing=True,
                        peds_in_crossing=peds_present,
                    )
            else:
                self._stopped_since.pop(tid, None)
                if not inside or (speed is not None and speed >= 1.5):
                    self._stopped_reported.discard(tid)

            # Vehicle entering the crosswalk while a pedestrian phase is active
            # or while somebody is still inside.
            if inside and not was_inside and (peds_present or ped_phase):
                self._record(
                    "conflict",
                    now,
                    image,
                    cooldown_key=tid,
                    cooldown_s=5.0,
                    severity="critical" if peds_present else "warning",
                    message=(
                        f"vehicle #{tid} entered crossing during "
                        f"{phase or 'unknown phase'}"
                        + (" with pedestrian(s) inside" if peds_present else "")
                    ),
                    track_id=tid,
                    vehicle_class=str(vehicle.vehicle_class),
                    speed_kmh=None if speed_kmh is None else round(float(speed_kmh), 1),
                    phase=phase,
                    cycle=cycle,
                    peds_in_crossing=peds_present,
                    in_crossing=True,
                )

            # Near miss: closing speed toward an in-crossing pedestrian.
            if (
                motion.velocity_mps is not None
                and speed is not None
                and speed >= self.cfg.near_miss_min_speed_mps
            ):
                vx, vy = motion.velocity_mps
                vpos = motion.position
                for ped in inside_peds:
                    pground = self.zone.ground_of(*ped.foot_xy)
                    dx = pground[0] - vpos[0]
                    dy = pground[1] - vpos[1]
                    distance = float(np.hypot(dx, dy))
                    if distance < 0.05:
                        continue
                    # Positive when the vehicle is moving toward the pedestrian:
                    # r = pedestrian - vehicle, so r·v_vehicle / |r| is the
                    # rate at which the gap is closing.
                    closing = (dx * vx + dy * vy) / distance
                    if closing <= 0.5:
                        continue
                    ttc = distance / closing
                    if ttc <= self.cfg.near_miss_ttc_s and distance <= self.cfg.near_miss_max_distance_m:
                        self._record(
                            "near_miss",
                            now,
                            image,
                            cooldown_key=(tid, int(ped.track_id)),
                            cooldown_s=self.cfg.near_miss_cooldown_s,
                            severity="critical" if ttc <= 1.0 else "warning",
                            message=(
                                f"vehicle #{tid} closing on pedestrian "
                                f"#{ped.track_id}: TTC {ttc:.1f}s at {distance:.1f}m"
                            ),
                            track_id=tid,
                            vehicle_class=str(vehicle.vehicle_class),
                            ped_track_id=int(ped.track_id),
                            speed_kmh=round(float(speed_kmh), 1) if speed_kmh is not None else None,
                            ttc_s=round(float(ttc), 2),
                            distance_m=round(distance, 2),
                            closing_mps=round(float(closing), 2),
                            phase=phase,
                            cycle=cycle,
                        )

            self._prune_speed_state(tid, inside, speed)

        # Prune stale vehicle tracks from tracker/state.
        for removed in self.tracker.prune(now):
            self._in_crossing.discard(removed)
            self._overspeed_streak.pop(removed, None)
            self._stopped_since.pop(removed, None)
            self._stopped_reported.discard(removed)
            self._last_vehicle_classes.pop(removed, None)
            self.vehicle_speeds.pop(removed, None)

        self._last_vehicle_snapshots = list(snapshots)
        self._analyze_pedestrians_and_beacon(
            image, observations, vehicles, state, pedestrians, now
        )
        return snapshots

    def _analyze_pedestrians_and_beacon(
        self, image, observations, vehicles, state, pedestrians, now
    ) -> None:
        phase = None if state is None else getattr(state, "phase", None)
        cycle = None if state is None else getattr(state, "cycle", None)
        peds_present = len(pedestrians)
        # -- pedestrian fall heuristic ------------------------------------ #
        for obs in observations:
            tid = int(obs.track_id)
            if not self.zone.contains(*obs.foot_xy):
                self._fall_streak.pop(tid, None)
                continue
            if person_down(obs.bbox, getattr(obs, "keypoints", None)):
                self._fall_streak[tid] += 1
                if self._fall_streak[tid] == max(int(self.cfg.fall_min_frames), 1):
                    self._record(
                        "pedestrian_down",
                        now,
                        image,
                        cooldown_key=tid,
                        cooldown_s=self.cfg.fall_cooldown_s,
                        severity="critical",
                        message=f"pedestrian #{tid} appears to be down in the crossing",
                        track_id=tid,
                        confidence=round(float(obs.confidence), 3),
                        phase=phase,
                        cycle=cycle,
                        in_crossing=True,
                    )
            else:
                self._fall_streak[tid] = 0

        # -- emergency vehicle beacon (advisory only) --------------------- #
        vehicle_present = bool(vehicles)
        if self.beacon_detector.update(image, now, vehicle_present):
            classes = sorted(
                {
                    self._last_vehicle_classes.get(int(v.track_id), str(v.vehicle_class))
                    for v in vehicles
                }
            )
            self._record(
                "emergency_vehicle",
                now,
                image,
                cooldown_s=0.0,
                severity="warning",
                message=(
                    "possible emergency vehicle (flashing red/blue beacon); "
                    "advisory alert only, signal control unchanged"
                ),
                beacon_flashes="red+blue",
                vehicle_ids=[int(v.track_id) for v in vehicles],
                vehicle_classes=classes,
                phase=phase,
                cycle=cycle,
                advisory_only=True,
            )

    def _prune_speed_state(self, tid: int, inside: bool, speed: float | None) -> None:
        if not inside and speed is not None and speed >= 1.5:
            self._stopped_since.pop(tid, None)
            self._stopped_reported.discard(tid)
        if speed is not None and speed * 3.6 <= self.cfg.speed_limit_kmh:
            self._overspeed_streak[tid] = 0

    # -- summary ---------------------------------------------------------- #

    def summary(self) -> dict:
        return {
            "counts": dict(self.counts),
            "night_frames": int(self.night_frames),
            "vehicle_observations": int(self.vehicle_observations),
            "max_speed_kmh": None if self.max_speed_kmh is None else round(self.max_speed_kmh, 1),
            "events": int(sum(self.counts.values())),
        }
