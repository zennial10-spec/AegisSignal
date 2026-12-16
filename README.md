# Adaptive Crosswalk — camera-assisted pedestrian phase extension

A signalized crosswalk that watches the crossing and asks for a bounded extension
when somebody is not going to make it across in time — older adults, wheelchair
users, people on crutches or with walking aids, or anyone whose observed walking
speed says they will still be in the road when the phase expires.

The prototype extension is **+7 seconds**, capped at two grants per pedestrian
phase. The worst case is therefore +14 s, never "however long somebody is on the
camera".

![pipeline](docs/pipeline.svg)

## The one rule everything else follows

```
camera -> PC: is anybody going to be stranded?  --ask-->  ESP32: grant or refuse
```

**The ESP32 owns the signal. The PC may only ask.** The microcontroller runs a
fixed-time cycle, clamps every request to its own caps, and refuses everything the
moment the PC stops sending heartbeats. If the vision stack is wrong, slow, or
crashes, the crossing keeps behaving exactly like the fixed-time crossing it
replaced. That is the whole safety argument, and it is the reason the vision code is
allowed near a pedestrian signal at all.

## What is verified today

| | Status |
|---|---|
| Decision policy | unit tested, 71 tests green |
| Wire protocol (both directions) | round-trip tested; runs over serial and HTTP |
| Crosswalk geometry + speed estimation | tested against a known 1.0 m/s walk |
| Signal controller rules | grant, clamp, cap, hard-close and stale-cycle all tested |
| Session loop + event log + metrics | end-to-end tested with a stub camera |
| Firmware + camera | **v0.2.0 built, flashed and verified on ESP32-CAM hardware**: live clamp checks 7/7 on v0.2 (`pc/tools/hw_check.py`), OV2640 MJPEG stream at 640×480, protocol API concurrent with the stream |
| Transport failure handling | unit tested: HTTP/socket timeout → `LinkError`, session falls back to fixed timing; dropped MJPEG stream ends gracefully |
| ESP32-CAM WiFi + HTTP | verified live: SoftAP `AdaptiveCrossing`, stream on `:80/stream`, protocol API on `:81` |
| Camera / YOLOv8 stage | verified on the live ESP32-CAM MJPEG stream (pose inference ~15 ms/frame) |
| Browser dashboard | verified live from the ESP32-camera feed (annotated skeleton, `/stream`, `/status`, `/events`) |
| Frame labeler | written; not yet exercised on a real clip |

## Quickstart (no hardware needed)

```bash
cd pc
pip install -r requirements.txt
python -m pytest                       # 71 tests, ~0.5 s
python -m adaptive_crossing check-config
python -m adaptive_crossing run --transport dry_run --source webcam --dashboard
```

`--transport dry_run` runs the entire vision and policy path and logs every decision
**without sending anything to a signal**. This is the correct first run and the only
mode to use until the firmware has been verified on the bench.

Then, with the board wired and flashed:

```bash
python -m adaptive_crossing probe --port COM3              # watch the firmware talk
python tools/hw_check.py --port COM3                       # live clamp proof: expect 7/7
python -m adaptive_crossing run --transport serial --source webcam --dashboard
```

To run **through the ESP32-CAM camera** (v0.2.0), join the ESP32's WiFi hotspot
`AdaptiveCrossing` (password `crosswalk1234`) and:

```bash
python -m adaptive_crossing run --transport http --source esp32 --dashboard
```

The camera streams MJPEG at `http://192.168.4.1/stream`; the same protocol runs over
HTTP at `http://192.168.4.1:81` (`/health`, `/state`, `/extend`). Stream and API are
separate HTTP server instances so watching the camera never blocks an extension
request. The board owns timing and clamping; `hw_check.py` replaces the simulator
with the real device and tries every refusal rule against the firmware over UART.

## How the decision is made

For each tracked pedestrian whose foot point is inside the crosswalk polygon:

```
required_seconds = (metres_still_to_walk - 0.5 m) / max(observed_speed, 0.6 m/s) + 1.0 s
```

Ask for an extension when `required_seconds + latency_budget > seconds_left_in_phase`.

The speed floor is **0.6 m/s**, not the 1.2 m/s design speed used for sign timing.
That is the accessibility floor: someone walking at 0.6 m/s is the person this
project exists for, and planning at 1.2 m/s is exactly the assumption that leaves
them in the road. A pedestrian measured slower than the floor is planned at the
floor; a pedestrian with too few samples to estimate is *also* planned at the floor,
which can only produce an unnecessary extension, never a missing one.

The latency budget term is not decoration. Without it, a request that needs 0.9 s to
travel through capture, inference and the UART arrives too late to be useful, and the
system is confidently wrong at exactly the moment it matters.

## Metrics

Three numbers, defined so they cannot be redefined after the fact:

- **Detection quality** — fraction of processed frames with a person detected, plus
  observation counts. Strict precision/recall comes from the frame labeler.
- **Response time** — decision → firmware ack, reported separately from the time
  from first sighting to decision, so a slow model is not confused with a slow link.
- **Unnecessary extension** — granted, but nobody was still in the crosswalk at the
  moment the *original* deadline would have expired. That is a fact about the
  recording, not the policy's opinion of itself.

Details and formulas: [docs/metrics.md](docs/metrics.md).

## Repository layout

```
firmware/esp32cam_signal/   PlatformIO project: signal controller, LEDs, UART protocol
  src/config.h              every timing, cap and pin in one place
  src/main.cpp              cycle, clamp rules, command handling
pc/adaptive_crossing/
  protocol.py               the JSON contract, shared by both sides
  policy.py                 required-time rule (pure, no I/O)
  zone.py                   homography, crosswalk polygon, speed estimation
  perception.py             YOLOv8-pose detect + track + foot point
  capture.py                webcam / video file / ESP32 MJPEG stream
  link.py                   serial, HTTP and dry-run transports
  controller.py             the session loop
  metrics.py                the three headline numbers
  overlay.py  dashboard.py  live annotated view
  labeler.py                frame labelling -> YOLO .txt
  cli.py                    run / replay / probe / check-config
pc/tests/                   the test suite; no camera or board required
pc/tools/hw_check.py        live check that the flashed firmware enforces its clamps
docs/                       architecture, safety, metrics, wiring
```

## Bounds, in one place

Quoting these in a report is easier than re-deriving them:

| Quantity | Value |
|---|---|
| Extension per grant | 7 s |
| Grants per pedestrian phase | 2 |
| Maximum added delay per cycle | 14 s |
| Refusal window before phase end | 1.5 s |
| PC heartbeat timeout | 1.5 s |
| State stream rate | 20 Hz |
| Pedestrian phase, fixed time | 12 s green + 7 s clearance |

## Roadmap

1. **v0.2 — delivered.** ESP32-CAM serves MJPEG on `:80/stream` and the same JSON
   protocol over HTTP on `:81` from its own SoftAP, alongside the serial transport.
2. **v0.3** — assistive-device classes (cane, crutch, wheelchair, walker). COCO has
   none of them, so this needs the labeler and a small fine-tune; `Pedestrian`
   already carries the `mobility_hint` field for it.
3. **v0.4** — VLM second opinion on ambiguous tracks only, invoked at low frame rate
   and advisory-only, so it cannot affect timing directly.
4. **Later** — multi-camera handoff, push-button demand, real controller integration.

## Hardware

Verified hardware: an ESP32-CAM (ESP-32S module, ESP32-D0WD-V3, 4 MB flash) on a
2×8 side header, wired to a CH9102 USB-TTL adapter. Pin map, flashing procedure and
power checklist: [docs/wiring.md](docs/wiring.md).

## License

MIT.
