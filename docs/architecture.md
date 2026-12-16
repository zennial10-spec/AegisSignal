# Architecture

## Two processes, one contract

```
ESP32-CAM                     PC                                  ESP32 signal controller
camera ──MJPEG──▶ capture ─▶ perception ─▶ zone ─▶ policy ──ask──▶ cycle + clamps ──▶ lamps
                                  │             └────▶ event log ──▶ metrics/report
                                  │                                  ◀──state────┘
                                  ├─▶ vehicle detect ─▶ safety monitor (advisory only)
                                  ├─▶ luma/night ──────▶ earlier-ask margin only
                                  └─▶ optional async VLM ─▶ review-only scene notes
```

The camera and the signal controller are the **same physical board** in this
prototype (an ESP32-CAM does both), but they are separate concerns in the code and
will be separate boards in any real deployment. Keeping them conceptually split now
means the PC never grows a dependency on them being co-located.

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `protocol.py` | The JSON contract. Both directions, one decoder. | nothing |
| `policy.py` | `required_seconds` and `decide`. Pure functions. | `protocol` |
| `zone.py` | Homography, polygon membership, speed estimation. | numpy |
| `perception.py` | YOLOv8-pose detect + track, foot point; optional COCO vehicle detector. | ultralytics |
| `safety.py` | Advisory vehicle speed/conflict/incident/night/beacon monitor, evidence hashing/webhook. | zone, opencv |
| `vlm.py` | Optional local VLM scene notes on a latest-frame-wins worker. | transformers (optional) |
| `capture.py` | Frame sources: webcam, file, ESP32 MJPEG. | opencv |
| `link.py` | Transports: serial, HTTP, dry-run simulator. | pyserial |
| `controller.py` | The loop that joins it all, and the event log. | everything |
| `metrics.py` | Turns a log into the three headline numbers. | `events` |
| `replay.py` | Counterfactual policy sweep over recorded track snapshots. | `policy`, `metrics` |
| `calibrate.py` | Four-corner calibration validation and scoped config write. | `zone`, `yaml` |
| `overlay.py`, `dashboard.py` | Live annotated view, safety panel, evidence/report, calibration wizard. | opencv, fastapi |
| `cli.py` | Entry points. | all |

The dependency arrow only points one way: `policy` knows nothing about cameras, and
`metrics` knows nothing about YOLO. That is what makes the policy testable in
milliseconds without a model.

## Why the policy is a rule and not a network

The claim is "we add time when someone needs it, and not otherwise". A rule you can
read is auditable against that claim; a classifier is not, without a pile of
explainability work that would dwarf the project. The rule has three inputs — distance
left, observed speed, time left — and each is separately measurable and separately
wrong-able, which is what a science report wants.

The learned parts stay where they belong: detecting people, tracking them, and
finding their feet. That is a perception problem, and YOLOv8-pose is very good at it.

## Timing budget

Where the 1.5 s of dead time between "person detected" and "signal extended" goes:

| Stage | Typical | Notes |
|---|---|---|
| Camera exposure + JPEG encode | 60–120 ms | ESP32-CAM at 640×480 |
| MJPEG over WiFi + decode | 50–150 ms | the reason a wired demo is nicer |
| YOLOv8n-pose inference | 13.4 ms isolated / ~13 ms in loop | measured on RTX 4060; see `docs/performance.md` |
| YOLOv8n vehicle inference | 11.3 ms isolated / ~12 ms in loop | optional advisory path, every Nth frame (N=2 default) |
| Ground projection + policy | < 1 ms | trivial arithmetic |
| Optional VLM scene note | ~1.5 s warm, ~7 s cached load | async only; never awaited by the decision loop |
| UART request + firmware ack | 5–20 ms | 115200 baud, one short line; re-measure when board returns |

Which is why the policy carries a `latency_budget_s` of 0.6 s rather than pretending
the decision is instantaneous. Measure yours with:

```bash
python -m adaptive_crossing replay runs/session-....jsonl
```

`mean_decision_latency_s` is frame-processing-start-to-decision (after the source
has returned a frame); `mean_response_s` is decision-to-ack. Add measured camera
capture/decode time for the full live figure; the PC-only floor is quantified in
`docs/performance.md`.

## Freshness

The firmware reports `end_in_ms` when it *sends*, at 20 Hz. The PC projects that value
forward with its own monotonic clock before deciding, because acting on a 50 ms-old
deadline is how you make an off-by-one-frame extension at the worst possible moment.

## Transports

One protocol, three implementations, chosen in `config.yaml`:

- `serial` — UART0 at 115200. Works with no WiFi, and is the bring-up path.
- `http` — the same JSON over the ESP32's web server, for when the board is untethered.
- `dry_run` — an in-process `SimulatedSignal` with the same clamps, for development
  and for the tests. It exists so the entire PC stack runs before the hardware does.

`dry_run` mirrors the firmware's rules; it does **not** define them. In a real rig the
MCU's numbers win, always.
