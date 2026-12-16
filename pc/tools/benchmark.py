"""Latency / throughput floor benchmark for the PC side of the crossing.

Measures, on this machine with the configured models:

* pose model call time (the pedestrian path that can request an extension)
* vehicle model call time (the advisory safety path)
* effective combined frame cost with vehicle inference every N frames
* actual crossing loop processing speed (stub camera + dry-run link, real models)
* optional VLM backend load + single-image latency (``--vlm``)

It does not measure camera capture or ESP32/HTTP/UART round-trip: those are
hardware floors, to be measured when the board/network is back. Run with:

    python tools/benchmark.py --frames 15
    python tools/benchmark.py --frames 5 --vlm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_crossing.capture import Frame
from adaptive_crossing.config import Config, load
from adaptive_crossing.controller import CrossingSession
from adaptive_crossing.link import DryRunLink, SimulatedSignal
from adaptive_crossing.perception import Perception


def synthetic_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Bright synthetic road scene: deterministic, no dataset or camera needed."""
    image = np.full((height, width, 3), 118, dtype=np.uint8)
    cv2.rectangle(image, (0, height // 2), (width, height), (90, 92, 96), -1)
    for i in range(6):
        x = int(width * 0.28) + i * 34
        cv2.line(image, (x, height // 2 + 20), (x - 18, height - 10), (235, 235, 235), 8)
    cv2.rectangle(image, (0, 0), (width, 70), (150, 160, 180), -1)
    cv2.circle(image, (width - 60, 40), 22, (210, 210, 180), -1)
    # Stylized waiting person gives the optional VLM something concrete to note.
    px, py = int(width * 0.18), height // 2 - 10
    cv2.circle(image, (px, py - 44), 9, (180, 160, 130), -1)
    cv2.rectangle(image, (px - 9, py - 36), (px + 9, py + 10), (190, 90, 60), -1)
    cv2.line(image, (px - 6, py + 10), (px - 8, py + 42), (40, 45, 70), 6)
    cv2.line(image, (px + 6, py + 10), (px + 9, py + 42), (40, 45, 70), 6)
    return image


def _percentiles(samples_ms: list[float]) -> dict:
    arr = np.array(samples_ms, dtype=float)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "fps_from_ms": round(1000.0 / float(arr.mean()), 2) if arr.mean() > 0 else None,
    }


def measure_calls(fn, warmup: int, frames: int) -> dict:
    for _ in range(max(warmup, 1)):
        fn()
    samples: list[float] = []
    for _ in range(max(frames, 1)):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000.0)
    return _percentiles(samples)


class _ArraySource:
    """Reusable frame source for measuring the isolated PC loop."""

    name = "bench"

    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self._reads = 0

    def read(self):
        self._reads += 1
        return Frame(self._reads, self.image, time.monotonic())

    def close(self) -> None:
        pass


def benchmark_models(cfg: Config, image: np.ndarray, frames: int, warmup: int) -> dict:
    pcfg = replace(cfg.perception, aid_model=None)
    perception = Perception(pcfg)
    pose = measure_calls(lambda: perception.process(image), warmup, frames)

    vehicle = None
    if pcfg.vehicle_model:
        vehicle_perception = Perception(replace(pcfg, model=pcfg.model))
        vehicle = measure_calls(
            lambda: vehicle_perception.process_vehicles(image), warmup, frames
        )

    cadence = max(int(cfg.perception.vehicle_every_n_frames), 1)
    combined_ms = pose["mean_ms"] + (0.0 if vehicle is None else vehicle["mean_ms"] / cadence)
    every_frame_ms = pose["mean_ms"] + (0.0 if vehicle is None else vehicle["mean_ms"])
    return {
        "device_requested": pcfg.device,
        "pose_model": pcfg.model,
        "imgsz": pcfg.imgsz,
        "pose": pose,
        "vehicle_model": pcfg.vehicle_model,
        "vehicle": vehicle,
        "vehicle_every_n_frames": cadence,
        "combined_expected": {
            "with_cadence_ms": round(combined_ms, 3),
            "with_cadence_fps": round(1000.0 / combined_ms, 2) if combined_ms else None,
            "vehicle_every_frame_ms": round(every_frame_ms, 3),
            "speedup_vs_every_frame": round(every_frame_ms / combined_ms, 3)
            if combined_ms
            else None,
        },
        "interpretation": (
            "model call latencies measured locally; camera capture and ESP32/UART "
            "round-trip are separate hardware floors"
        ),
    }


def _loop_once(cfg: Config, image: np.ndarray, frames: int) -> dict:
    signal = SimulatedSignal(cycle=(("VEH_GREEN", 12000), ("PED_GREEN", 12000)))
    perception_cfg = replace(cfg.perception, aid_model=None)
    perception = Perception(perception_cfg)
    # Warm both models before the timed loop; otherwise first-call load dominates
    # a short measurement and hides the steady-state loop cost.
    for _ in range(3):
        perception.process(image)
        if perception_cfg.vehicle_model and cfg.safety.enabled:
            perception.process_vehicles(image)
    session = CrossingSession(
        cfg,
        DryRunLink(signal),
        _ArraySource(image),
        perception=perception,
        dry_run=True,
    )
    stats = session.run(max_frames=max(frames, 1))
    summary = stats.summary()
    return {
        "frames": stats.frames,
        "duration_s": summary["duration_s"],
        "loop_fps": summary["fps"],
        "mean_frame_ms": round(summary["duration_s"] * 1000 / max(stats.frames, 1), 3),
        "mean_person_inference_ms": round(summary["mean_person_inference_s"] * 1000, 3),
        "mean_vehicle_inference_ms": round(summary["mean_vehicle_inference_s"] * 1000, 3),
        "mean_decision_latency_ms": round(summary["mean_decision_latency_s"] * 1000, 3),
        "vehicle_model": perception_cfg.vehicle_model,
        "vehicle_every_n_frames": perception_cfg.vehicle_every_n_frames,
        "safety_enabled": cfg.safety.enabled,
    }


def benchmark_loop(cfg: Config, image: np.ndarray, frames: int) -> dict:
    """Compare pose-only, vehicle every frame, and vehicle cadence 2 loops."""
    base = replace(
        cfg,
        safety=replace(cfg.safety, save_evidence_frames=False),
        perception=replace(cfg.perception, aid_model=None),
        vlm=replace(cfg.vlm, enabled=False),
    )
    pose_only = replace(
        base,
        safety=replace(base.safety, enabled=False),
        perception=replace(base.perception, vehicle_model=None),
    )
    every_frame = replace(
        base,
        perception=replace(base.perception, vehicle_every_n_frames=1),
    )
    cadence = max(int(base.perception.vehicle_every_n_frames), 1)
    variants = {
        "pose_only": _loop_once(pose_only, image, frames),
        "safety_vehicle_every_frame": _loop_once(every_frame, image, frames),
        "safety_vehicle_cadence": _loop_once(base, image, frames),
    }
    pose_fps = variants["pose_only"]["loop_fps"] or 0.0
    every_fps = variants["safety_vehicle_every_frame"]["loop_fps"] or 0.0
    cadence_fps = variants["safety_vehicle_cadence"]["loop_fps"] or 0.0
    return {
        "configured_cadence": cadence,
        "variants": variants,
        "cadence_speedup_vs_every_frame": round(cadence_fps / every_fps, 3)
        if every_fps
        else None,
        "pose_only_fps": pose_fps,
        "note": "stub camera + dry-run link; excludes camera capture and board RTT",
    }


def benchmark_vlm(cfg: Config, image: np.ndarray) -> dict:
    from adaptive_crossing.vlm import TransformersVlmBackend

    vlm_cfg = replace(cfg.vlm, enabled=True)
    backend = TransformersVlmBackend(vlm_cfg)
    started = time.perf_counter()
    text = backend(image)
    elapsed = time.perf_counter() - started
    warm_text = backend(image)
    return {
        "model": vlm_cfg.model,
        "device": backend.device,
        "load_s": backend.load_s,
        "first_call_total_s": round(elapsed, 3),
        "warm_infer_s": backend.last_infer_s,
        "text": text,
        "warm_text": warm_text,
        "note": "async advisory only; never awaited by the crossing loop",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--vlm", action="store_true", help="also measure local VLM latency")
    parser.add_argument("--out", default=None, help="write JSON report to this path")
    args = parser.parse_args()

    cfg = load(args.config)
    image = synthetic_frame(cfg.camera.width, cfg.camera.height)
    report: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frames": args.frames,
        "models": benchmark_models(cfg, image, args.frames, args.warmup),
        "loop": benchmark_loop(cfg, image, args.frames),
    }
    if args.vlm:
        report["vlm"] = benchmark_vlm(cfg, image)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
