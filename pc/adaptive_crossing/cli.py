"""Command line entry points.

    python -m adaptive_crossing run --transport dry_run --source webcam
    python -m adaptive_crossing run --transport serial --source esp32 --dashboard
    python -m adaptive_crossing replay runs/session-....jsonl
    python -m adaptive_crossing probe --port COM3
    python -m adaptive_crossing check-config

``run`` with ``--transport dry_run`` is the recommended first run: the whole vision
and policy path executes, decisions are logged, and nothing is ever sent to a signal.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import __version__
from .capture import open_source
from .config import DEFAULT_PATH, Config, load
from .controller import CrossingSession
from .events import EventLog, read_events
from .link import LinkError, make_link
from .metrics import evaluate, format_summary
from .safety import describe_safety_event


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive_crossing",
        description="Camera-assisted pedestrian phase extension for a signalized crosswalk.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a session")
    run.add_argument("--source", choices=["webcam", "esp32", "file"], default=None)
    run.add_argument("--camera-index", type=int, default=None, help="webcam index")
    run.add_argument("--file", default=None, help="video file when --source file")
    run.add_argument("--transport", choices=["dry_run", "serial", "http"], default=None)
    run.add_argument("--port", default=None, help="serial port, e.g. COM3")
    run.add_argument("--url", default=None, help="ESP32 protocol base URL for --transport http (camera stream URL stays camera.esp32_url)")
    run.add_argument("--frames", type=int, default=None, help="stop after N frames")
    run.add_argument("--dry-run", action="store_true",
                     help="decide and log but never send an extension request")
    run.add_argument("--dashboard", action="store_true", help="serve the live browser view")
    run.add_argument("--no-log", action="store_true", help="do not write a session log")
    run.add_argument("--speed-floor", type=float, default=None,
                     help="override the walking-speed floor (m/s)")
    run.add_argument("--want-ms", type=int, default=None, help="extension size (ms)")
    run.add_argument("--vlm", action="store_true",
                     help="enable optional async VLM scene notes (advisory only)")

    replay = sub.add_parser("replay", help="summarise a session log")
    replay.add_argument("log", help="path to a session JSONL log")

    probe = sub.add_parser("probe", help="listen to the firmware and print messages")
    probe.add_argument("--port", default=None)
    probe.add_argument("--seconds", type=float, default=6.0)

    sub.add_parser("check-config", help="load config.yaml and print the derived setup")

    label = sub.add_parser("label", help="label frames from a clip and write YOLO labels")
    label.add_argument("--video", required=True, help="path to a clip")
    label.add_argument("--out", default="eval/labels", help="output directory")
    label.add_argument("--stride", type=int, default=15, help="keep every Nth frame")
    label.add_argument("--max-frames", type=int, default=400)
    label.add_argument("--port", type=int, default=8100)
    return parser


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    camera = cfg.camera
    if getattr(args, "source", None):
        camera = replace(camera, source=args.source)
    if getattr(args, "camera_index", None) is not None:
        camera = replace(camera, index=args.camera_index)
    if getattr(args, "file", None):
        camera = replace(camera, file=args.file)

    link = cfg.link
    if getattr(args, "transport", None):
        link = replace(link, transport=args.transport)
    if getattr(args, "port", None):
        link = replace(link, serial_port=args.port)
    if getattr(args, "url", None):
        link = replace(link, esp32_base_url=args.url.rstrip("/"))

    policy = cfg.policy
    if args.speed_floor is not None:
        policy = replace(policy, walk_speed_floor_mps=args.speed_floor)
    if args.want_ms is not None:
        policy = replace(policy, want_ms=args.want_ms)

    vlm = cfg.vlm
    if getattr(args, "vlm", False):
        vlm = replace(vlm, enabled=True)

    return replace(cfg, camera=camera, link=link, policy=policy, vlm=vlm)


def _open_link(cfg: Config):
    return make_link(
        cfg.link.transport,
        port=cfg.link.serial_port,
        baud=cfg.link.baud,
        base_url=cfg.link.esp32_base_url,
        timeout_s=cfg.link.timeout_s,
    )


def _status_provider(session: CrossingSession):
    """Build the dashboard status payload from the session's current state."""

    def status() -> dict:
        now = time.monotonic()
        state = session.current_state(now)
        stats = session.stats
        return {
            "phase": None if state is None else state.phase,
            "end_in_s": None if state is None else round(state.end_in_s, 1),
            "cycle": None if state is None else state.cycle,
            "ext_ms": 0 if state is None else state.ext_ms,
            "pc_link": bool(state and state.pc_link),
            "dry_run": session.dry_run,
            "frames": stats.frames,
            "in_zone": session.last_in_zone,
            "requests": stats.requests,
            "granted": stats.granted,
            "decision_latency_s": (
                stats.decision_latencies_s[-1] if stats.decision_latencies_s else None
            ),
            "night": bool(session.night),
            "vehicles": len(session.last_vehicles),
            "max_speed_kmh": None if session.safety is None else session.safety.max_speed_kmh,
            "safety_counts": dict(stats.safety_counts),
            "emergency": bool(
                session.safety is not None and session.safety.emergency_active(now)
            ),
            "vlm": None if session.vlm is None else session.vlm.status(),
        }

    return status


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load(args.config), args)

    source = open_source(cfg.camera)
    link = _open_link(cfg)
    dry_run = args.dry_run or cfg.link.transport == "dry_run"

    log = None
    log_path = None
    if not args.no_log:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        log_path = Path(cfg.logging.dir) / f"session-{stamp}.jsonl"
        log = EventLog(log_path)

    session = CrossingSession(cfg, link, source, log=log, dry_run=dry_run)

    on_frame = None
    dashboard = None
    if args.dashboard:
        from .dashboard import DashboardServer, LiveState

        from .overlay import annotate, to_jpeg

        live = LiveState()
        live.config_path = str(args.config) if args.config else str(DEFAULT_PATH)
        live.log_path = str(log_path) if log_path else None
        live.frame_width = cfg.camera.width
        live.frame_height = cfg.camera.height
        live.speed_limit_kmh = cfg.safety.speed_limit_kmh
        live.evidence_dir = str(Path(cfg.safety.evidence_dir).resolve())
        dashboard = DashboardServer(cfg.dashboard.host, cfg.dashboard.port, live)
        status = _status_provider(session)
        last_event = {"count": 0}

        def on_frame(payload) -> None:
            image = annotate(
                payload["frame"],
                payload["observations"],
                session.zone,
                payload["state"],
                payload["decision"],
                vehicles=payload.get("vehicles"),
                vehicle_speeds=payload.get("vehicle_speeds"),
                night=bool(payload.get("night")),
                emergency=bool(payload.get("emergency")),
            )
            state = payload["state"]
            decision = payload["decision"]
            sample = {
                "phase": None if state is None else state.phase,
                "cycle": None if state is None else state.cycle,
                "end_in_s": None if state is None else round(state.end_in_s, 2),
                "required_s": None
                if decision is None or not decision.required_s
                else round(decision.worst_required_s, 2),
                "in_zone": len(payload["snapshots"]),
                "request": bool(decision is not None and decision.request),
                "want_ms": int(decision.want_ms) if decision is not None and decision.request else 0,
                "night": bool(payload.get("night")),
            }
            live.publish(to_jpeg(image), status(), sample=sample)

            if decision is not None and decision.request and session.stats.requests > last_event["count"]:
                last_event["count"] = session.stats.requests
                live.note("ext", f"+{decision.want_ms / 1000:.0f}s  {decision.reason}")

            for safety_event in payload.get("safety_events") or []:
                live.record_safety(safety_event)
                severity = safety_event.get("severity")
                if safety_event.get("kind") in ("vlm_advisory", "vlm_error"):
                    kind = "vlm"
                elif severity == "critical":
                    kind = "critical"
                else:
                    kind = "safety"
                live.note(kind, describe_safety_event(safety_event))

        dashboard.start()
        print(f"dashboard: {dashboard.url}  (Ctrl-C to stop)")

    print(
        f"running  camera={cfg.camera.source}  transport={cfg.link.transport}"
        f"  dry_run={dry_run}" + (f"  log={log_path}" if log_path else "")
    )

    try:
        stats = session.run(max_frames=args.frames, on_frame=on_frame)
    except LinkError as exc:
        print(f"link error: {exc}", file=sys.stderr)
        if dashboard:
            dashboard.stop()
        return 2
    except KeyboardInterrupt:
        stats = session.stats
        print("\ninterrupted")
    finally:
        if dashboard:
            dashboard.stop()

    print()
    print(f"frames {stats.frames}  people {stats.frames_with_people}"
          f"  requests {stats.requests}  granted {stats.granted}"
          f"  added {stats.extensions_ms} ms")
    if stats.safety_counts:
        print(f"safety {stats.safety_counts}  max speed {stats.safety.get('max_speed_kmh')} km/h")

    if log_path and log_path.exists():
        print()
        print(format_summary(evaluate(log_path)))
        print(f"\nlog: {log_path}")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    events = read_events(args.log)
    if not events:
        print(f"no events in {args.log}", file=sys.stderr)
        return 1
    print(format_summary(evaluate(events)))
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    """Print whatever the firmware says. The first thing to run at M0."""
    cfg = load(args.config)
    port = args.port or cfg.link.serial_port
    link = make_link("serial", port=port, baud=cfg.link.baud)
    print(f"listening on {port} for {args.seconds:.0f}s — press RST on the board now")
    try:
        link.open()
    except LinkError as exc:
        print(f"cannot open {port}: {exc}", file=sys.stderr)
        return 2

    deadline = time.monotonic() + args.seconds
    seen = 0
    try:
        while time.monotonic() < deadline:
            for message in link.poll():
                seen += 1
                print(message)
            time.sleep(0.05)
    finally:
        link.close()
    print(f"\n{seen} messages")
    return 0 if seen else 1


def cmd_check_config(args: argparse.Namespace) -> int:
    cfg = load(args.config)
    zone = cfg.zone()
    print(f"camera      {cfg.camera.source} {cfg.camera.width}x{cfg.camera.height}")
    print(f"transport   {cfg.link.transport} ({cfg.link.serial_port})")
    print(f"policy      floor {cfg.policy.walk_speed_floor_mps} m/s,"
          f" extension {cfg.policy.want_ms} ms, reaction {cfg.policy.reaction_s} s")
    print(f"crossing    {cfg.calibration.crossing_length_m} m long")
    if cfg.safety.enabled:
        print(f"safety      limit {cfg.safety.speed_limit_kmh:.0f} km/h,"
              f" night < {cfg.safety.night_luma_threshold:.0f} luma,"
              f" vehicle model {cfg.perception.vehicle_model or 'off'}"
              f" every {cfg.perception.vehicle_every_n_frames} frame(s)")
    else:
        print("safety      disabled")
    print(f"vlm         {'enabled' if cfg.vlm.enabled else 'off'} ({cfg.vlm.model})")
    centre = zone.centroid
    print(f"zone centre ({centre[0]:.0f}, {centre[1]:.0f}) px"
          f" -> {zone.forward_metres(*centre):.2f} m to far curb")
    print("calibration self-check OK")
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    from .labeler import run

    run(args.video, args.out, stride=args.stride, port=args.port, max_frames=args.max_frames)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "replay":
        return cmd_replay(args)
    if args.command == "probe":
        return cmd_probe(args)
    if args.command == "check-config":
        return cmd_check_config(args)
    if args.command == "label":
        return cmd_label(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
