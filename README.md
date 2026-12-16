# Adaptive Crosswalk — camera-assisted pedestrian phase extension

A signalized crosswalk that watches the crossing and asks for a bounded extension
when somebody is not going to make it across in time — older adults, wheelchair
users, people on crutches or with walking aids, or anyone whose observed walking
speed says they will still be in the road when the phase expires.

The extension is **up to +7 seconds per grant**, dynamically sized to the pedestrian's
needed time (rounded up to 0.5 s, minimum 1 s), capped at two grants per pedestrian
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
| Decision policy | unit tested: dynamic ask, early margin, night margin, latency budget, aid floors, group planning, hesitation, **116 tests green** |
| Wire protocol (both directions) | round-trip tested; runs over serial and HTTP |
| Crosswalk geometry + speed estimation | tested against a known 1.0 m/s walk; calibration wizard validates 4-click homography |
| Signal controller rules | grant, clamp, cap, hard-close and stale-cycle all tested |
| Session loop + event log + metrics | end-to-end tested with a stub camera; ACK loss recovered without duplicate grant; camera auto-reconnect |
| Firmware + camera | **v0.2.0 built, flashed and verified on ESP32-CAM hardware**: live clamp checks 7/7 on v0.2 (`pc/tools/hw_check.py`), OV2640 MJPEG stream at 640×480, protocol API concurrent with the stream |
| Transport failure handling | unit tested: HTTP/socket timeout and malformed reply → `LinkError`, session falls back to fixed timing; dropped MJPEG stream ends gracefully |
| Fault-injection matrix | **13/13 checks** (`pc/tools/fault_check.py`), documented in `docs/safety.md` |
| ESP32-CAM WiFi + HTTP | verified live: SoftAP `AdaptiveCrossing`, stream on `:80/stream`, protocol API on `:81` |
| Camera / YOLOv8 stage | verified on the live ESP32-CAM MJPEG stream (pose inference ~15 ms/frame); optional aid detector hook wired |
| Browser dashboard | live ESP32-CAM feed with skeleton overlay, evidence chart, session report/CSV, four-corner calibration wizard |
| Counterfactual replay | `eval/report.py` replays logs under 12 policy variants, writes HTML/Markdown/JSON + plots |
| Frame labeler + aid dataset | labeler written; `pc/tools/train_aids.py` prepares YOLO dataset / fine-tunes; not yet run on a real clip |
| Assistive-device classes | policy + perception support per-class aid hints; fine-tune needs labelled clips (v0.3) |
| Road-safety advisory layer | vehicle tracking/speed, overspeed, harsh braking, stopped-vehicle incidents, conflicts, near misses, pedestrian-down, night mode, emergency-beacon alerts; evidence JPEG + SHA-256 and human-review export |
| Optional local VLM | **ran on this RTX 4060** with SmolVLM-256M: asynchronous scene notes, advisory/review-only, off by default (`run --vlm`) |
| PC performance | measured pose-only / every-frame / cadenced loops plus VLM latency: see `docs/performance.md` and `eval/benchmark.json` |

## Quickstart (no hardware needed)

```bash
cd pc
pip install -r requirements.txt
python -m pytest                       # 116 tests, no camera or board needed
python -m adaptive_crossing check-config
python -m adaptive_crossing run --transport dry_run --source webcam --dashboard
# Optional: local VLM scene notes (downloads a ~0.5 GB model on first use).
python -m adaptive_crossing run --transport dry_run --source webcam --dashboard --vlm
```

With the live dashboard open:

- `http://127.0.0.1:8000/calibrate` — click the four crosswalk corners, enter
  tape-measured width and curb-to-curb length, validate and save to `config.yaml`
  (restart the run to apply).
- `http://127.0.0.1:8000/report` — session metrics, granted outcomes, CSV export.
- `python eval/report.py runs/session-*.jsonl --out eval/report` — counterfactual
  policy sweep plots + report from recorded logs.
- `python pc/tools/fault_check.py` — offline fault-injection matrix (expect 13/13).
- `python tools/benchmark.py --frames 40 --vlm --out ../eval/benchmark.json` —
  measured model/loop/VLM latency on this machine.
- `python tools/export_incidents.py runs/session-....jsonl --out incident-review.zip`
  — hash-verified incident bundle for a human reviewer; nothing is auto-reported.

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
required_seconds = (metres_still_to_walk - 0.5 m) / max(observed_speed, floor) + 1.0 s
```

Ask for an extension when
`required_seconds + latency_budget + early_margin + night_margin > seconds_left_in_phase`
(`night_margin` is 0 by day and `policy.night_extra_margin_s`, default 1 s, in low
light). The grant size is dynamic:
`ceil((required + latency_budget + early_margin + night_margin - remaining) / 0.5 s)`
clamped to `[min_want_ms, want_ms]`, so a pedestrian who barely misses gets a small
extension and the firmware still caps the total at two grants / 7 s each.

The speed floor is **0.6 m/s**, not the 1.2 m/s design speed used for sign timing.
That is the accessibility floor: someone walking at 0.6 m/s is the person this
project exists for, and planning at 1.2 m/s is exactly the assumption that leaves
them in the road. A pedestrian measured slower than the floor is planned at the
floor; a pedestrian with too few samples to estimate is *also* planned at the floor,
which can only produce an unnecessary extension, never a missing one. When the
optional aid detector provides a `mobility_hint`, the floor is lower for that class
(cane/crutch/walker 0.45 m/s, wheelchair 0.5 m/s). Recent motion nearly stopped
(hesitation) also falls back to the floor. Co-located pedestrians are planned as a
group at the slowest member's pace, and each track's input state is tracked as
approaching / crossing / cleared / left so a waiting bystander outside the polygon
is never treated as crossing.

The latency budget term is not decoration. Without it, a request that needs 0.9 s to
travel through capture, inference and the UART arrives too late to be useful, and the
system is confidently wrong at exactly the moment it matters.

## Road-safety advisory layer (PC only)

The latest software-only pass adds societal-safety features **without adding a
single signal-control command**:

- **Vehicles and speed:** a second YOLOv8 COCO model tracks `bicycle/car/motorcycle/
  bus/truck`; the calibrated ground homography converts motion to km/h. Sustained
  speed above `speed_limit_kmh + speed_tolerance_kmh` logs an overspeed event.
  Harsh braking, a vehicle stopped inside the crossing, a vehicle entering during a
  pedestrian phase or while people are inside, and closing-time near misses are
  separate event kinds. The vehicle detector runs every Nth frame
  (`vehicle_every_n_frames`, default 2) to preserve pedestrian-loop speed.
- **Night mode:** frame-luma hysteresis switches on below 55 and off above 75 by
  default. It lowers person confidence for recall and adds an earlier-ask margin;
  it never shortens a phase or delays an ask.
- **Pedestrian-down:** a conservative pose/bounding-box heuristic raises a critical
  advisory event for human review, not a medical diagnosis.
- **Emergency vehicle cue:** repeated red+blue beacon flashes with a vehicle present
  produce an advisory alert. There is **no emergency preemption** in firmware v0.2;
  the signal remains under its existing bounded controller.
- **Evidence and review:** incident frames are stored locally with SHA-256 in the
  JSONL log. `/report` lists them; `tools/export_incidents.py` verifies hashes and
  builds a ZIP for a human reviewer. An optional operator webhook sends metadata
  only. No facial recognition, identity inference, automated criminal suspicion,
  fines, or automatic police complaints.

Camera speed is an estimate, not calibrated enforcement metrology. Distances and
speeds are only as trustworthy as the four-corner calibration and the camera's
frame timing. See `docs/safety.md` for failure bounds and `docs/performance.md`
for measured throughput and the remaining hardware floor.

### Optional VLM scene notes

`--vlm` enables a local Hugging Face image-text-to-text model (default
`HuggingFaceTB/SmolVLM-256M-Instruct`) on a background worker. It annotates
periodic or safety-triggered frames with a short scene description; results are
logged as `vlm_advisory` with `review_required: true`. The crossing loop only
submits a frame and drains completed notes; it never waits for the model, and a
VLM error cannot affect a signal decision. First model load/download is seconds
to minutes depending on cache/network; measured warm inference is in
`docs/performance.md`.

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
  perception.py             YOLOv8-pose + optional COCO vehicle detect/track
  safety.py                 advisory speed/conflict/night/incident monitor + evidence
  vlm.py                    optional async local VLM scene notes (advisory only)
  capture.py                webcam / video file / ESP32 MJPEG stream
  link.py                   serial, HTTP and dry-run transports
  controller.py             the session loop
  metrics.py                the three headline numbers
  replay.py                 counterfactual policy sweep over recorded track logs
  calibrate.py              four-corner homography wizard + config.yaml writer
  overlay.py  dashboard.py  live annotated view, safety panel, evidence/report
  labeler.py                frame labelling -> YOLO .txt
  cli.py                    run / replay / probe / check-config / label
pc/tests/                   the test suite; no camera or board required
pc/tools/hw_check.py        live check that the flashed firmware enforces its clamps
pc/tools/fault_check.py     offline fault-injection matrix (13 checks)
pc/tools/train_aids.py      prepare YOLO aid dataset + fine-tune assistive-device detector
pc/tools/eval_detector.py   precision/recall on labelled frames (before/after fine-tune)
pc/tools/benchmark.py       measured model/loop/VLM latency and cadence speedup
pc/tools/vlm_check.py       real local VLM smoke check on an image
pc/tools/export_incidents.py hash-verified human-review incident ZIP
eval/report.py              counterfactual report generator (HTML/MD/JSON/plots)
eval/benchmark.json         measured PC performance snapshot (this machine)
docs/                       architecture, safety, metrics, performance, wiring
```

## What else was added for field use

- **Calibration wizard** at `/calibrate` in the dashboard: four clicked corners +
  width/length in metres, validates the homography and rewrites only the
  `calibration:` block of `config.yaml`.
- **Live evidence**: the dashboard chart plots remaining phase time against the
  slowest pedestrian's required time, marks requests, shows coverage / mean response
  / unnecessary rate for the session, and exports outcomes/timeline CSV.
- **Reliability**: HTTP timeouts and malformed replies become `LinkError`; an ACK
  lost after the firmware applied a grant is recovered from `state.grants` without a
  duplicate request; a dropped ESP32 stream reconnects automatically; full failure
  matrix is in `docs/safety.md`.
- **Counterfactual study**: `eval/report.py` replays the same logged tracks under
  alternative policy settings and plots the unnecessary-extension vs missed/insufficient
  trade-off. This is how policy thresholds get justified for a report without
  collecting a new clip for each variant.
- **Mobility-aid path**: labeler classes `cane/crutch/wheelchair/walker`, dataset
  preparation + fine-tune script, and perception/policy hooks (`perception.aid_model`)
  are ready; the remaining work is recording and labelling real clips.

## Bounds, in one place

Quoting these in a report is easier than re-deriving them:

| Quantity | Value |
|---|---|
| Extension per grant (firmware clamp) | 7 s max dynamic ask |
| Grants per pedestrian phase | 2 |
| Maximum added delay per cycle | 14 s |
| Refusal window before phase end | 1.5 s |
| PC heartbeat timeout | 1.5 s |
| Camera reconnect delay | `camera.reconnect_s` default 1.0 s |
| State stream rate | 20 Hz |
| Pedestrian phase, fixed time | 12 s green + 7 s clearance |

## Roadmap

1. **v0.2 — delivered.** ESP32-CAM serves MJPEG on `:80/stream` and the same JSON
   protocol over HTTP on `:81` from its own SoftAP, alongside the serial transport.
2. **Evidence/reliability layer — delivered.** Calibration wizard, live evidence
   chart + session report/CSV, counterfactual replay report, fault-injection matrix,
   camera auto-reconnect, ACK-loss recovery, dynamic/earlier requests, group and
   hesitation handling, mobility-aid integration hooks.
3. **v0.3** — assistive-device classes (cane, crutch, wheelchair, walker). The
   labeler, dataset prep (`pc/tools/train_aids.py`), perception hook and per-class
   policy floors are in place; what remains is labelled clips and a fine-tune.
4. **v0.4 — delivered as an optional advisory layer.** Local VLM scene notes run
   asynchronously at low rate and on safety triggers; they cannot affect timing.
   The same pass adds vehicle speed/incident/night/emergency monitoring and
   hash-verified human-review evidence export.
5. **Later / hardware-dependent** — real-road validation and labelled speed/incident
   clips, multi-camera handoff, push-button demand, any bounded emergency-preempt
   protocol, and real controller integration. The ESP32 is currently removed for
   software work; previously verified firmware clamps are unchanged.

## Hardware

Verified hardware: an ESP32-CAM (ESP-32S module, ESP32-D0WD-V3, 4 MB flash) on a
2×8 side header, wired to a CH9102 USB-TTL adapter. Pin map, flashing procedure and
power checklist: [docs/wiring.md](docs/wiring.md).

## License

MIT.
