# Performance: measured speed and the honest floor

This is a **PC-only measurement** made while the ESP32 is removed. It answers
"how much faster did the software get?" without pretending it is a live-road
end-to-end benchmark.

Reproduce from `pc/`:

```bash
python tools/benchmark.py --frames 40 --warmup 5 --vlm --out ../eval/benchmark.json
python tools/vlm_check.py --json
```

Raw snapshot: `eval/benchmark.json`.

## What was measured

Windows PC, RTX 4060 Laptop GPU, Python 3.12, YOLOv8n-pose + YOLOv8n COCO,
640×480 deterministic synthetic scene, 5 warm-up calls and 40 measured calls.
The crossing-loop comparison uses the real perception, policy, safety monitor and
dry-run link, but a stub camera and no dashboard JPEG encoding. Camera capture,
WiFi/UART transport and firmware acknowledgement are therefore **excluded**.

### Isolated model calls

| Call | Mean | p50 | p95 | Mean calls/s |
|---|---:|---:|---:|---:|
| YOLOv8n-pose, person path | 13.367 ms | 13.357 ms | 18.216 ms | 74.8 |
| YOLOv8n, vehicle path | 11.318 ms | 11.200 ms | 12.495 ms | 88.4 |

Calling both models every frame costs 24.685 ms on this isolated measurement.
Running the vehicle model every second frame lowers the expected combined model
cost to 19.026 ms, a **1.297×** reduction versus both models every frame.

### Actual crossing loop

| Loop variant | Mean time/frame | Measured loop FPS |
|---|---:|---:|
| Pose only, safety/vehicle monitor off | 13.258 ms | 75.43 |
| Safety monitor + vehicle inference every frame | 25.545 ms | 39.15 |
| Safety monitor + vehicle inference every 2nd frame | 19.893 ms | 50.27 |

The delivered cadence-2 configuration is **1.284× faster than the same safety
loop with vehicle inference every frame** in this run. The pose-only row is the
useful upper reference: adding the road-safety layer has a real cost, so the
report does not claim it is free.

These numbers are a snapshot, not a guarantee. They vary with GPU load, tracker
contents, detections and thermal state. The loop numbers, not the isolated model
estimates, are the ones to quote for the implemented pipeline.

## VLM latency

`HuggingFaceTB/SmolVLM-256M-Instruct`, CUDA:

| Quantity | Measured |
|---|---:|
| Cached model load | 7.016 s |
| First call including load | 8.922 s |
| Warm inference | 1.503 s |

The synthetic-scene smoke note was:
"Screen shows two people crossing a road and a car on the opposite side." This
only proves the backend runs and emits text; it is **not** a semantic-accuracy
result. Small VLMs can hallucinate, so every note is advisory and review-required.

A VLM at roughly 1.5 s per image cannot support a sub-0.6 s crossing-decision
budget, let alone pose-rate frame-by-frame control. That is why it is an async
scene-note worker, never awaited by the controller. Initial download time is
additional and network-dependent; the first uncached run on this machine took
about 70 s to fetch/load the model.

## Why this is the floor (and what is not proven)

### 1. The necessary pedestrian work has a measured cost

The pose model must run on every frame used for pedestrian decisions if we want
to preserve the current missed-person behaviour. In the actual loop that path is
about 13 ms/frame here. The pose-only loop (~75 FPS with a stub camera) is the
best reference point for the current model and image size; the new safety features
cannot make that path faster by wishing it so.

### 2. The second detector is the added cost; cadence bounds it

Every-frame vehicle inference took the loop from 13.258 ms to 25.545 ms/frame.
Cadence 2 reduced it to 19.893 ms/frame. This is the measured optimization. A
larger cadence would be cheaper but gives fewer fresh vehicle boxes/speed samples
and later incident cues; it is a declared trade-off, not a free win. TensorRT,
quantization or a smaller/custom model could change the floor, but each needs a
new accuracy and latency validation before being claimed.

### 3. VLM-in-the-control-loop is not viable on these measurements

The pose decision is ~13 ms; a warm VLM note is ~1.5 s, over 100× longer, before
its ~7 s cached load. Therefore real-time VLM signal control would miss the
project's own 0.6 s latency budget. The design keeps the VLM useful without
putting it on that impossible path.

### 4. The live hardware floor is still unmeasured

For a live run the useful approximation is:

```
T_pc      = T_pose + T_vehicle/N + T_projection/policy/safety
T_live    = T_camera_encode + T_capture/decode + T_pc + T_link
FPS_live <= min(camera_source_FPS, 1 / T_pc)
response  = T_decision + T_firmware_ack
```

The benchmark measures only `T_pc`. The ESP32's JPEG exposure/encode, MJPEG WiFi
transport, decode, and UART/HTTP acknowledgement are separate hardware floors.
**With the board removed, final live FPS and closed-loop response time cannot be
claimed.** Measure them after reconnecting with the session metrics and
`pc/tools/hw_check.py`; keep `policy.latency_budget_s` conservative until then.

### 5. Speed accuracy has a separate evidence floor

The synthetic tests prove the speed arithmetic and event plumbing, not real-world
km/h accuracy. Enforcement-grade speed requires a calibrated ground plane,
verified frame timing and comparison against labelled ground truth or radar/lidar.
The current calibration is still a placeholder until the real scene is measured.
Accordingly, overspeed and incident output is reviewable evidence, never an
automatic fine or police complaint.
