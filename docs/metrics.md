# Metrics: definitions, formulas, and how to defend them

The project makes three claims. Each has exactly one definition, fixed before any
data was collected, and each is computable from a session log with no manual step.

## 1. Detection quality

**Frame coverage** — fraction of processed frames containing at least one tracked
person, while a person was present.

```
coverage = frames_with_people / frames
```

Cheap, continuous, and it catches the failure that matters most in practice: a person
who is present but unseen for a second at the critical moment.

**Precision / recall** — from the labelled clip set produced by the frame labeler
(`python -m adaptive_crossing label`). Labels are written as YOLO `.txt`, so the same
annotations serve the report and a future fine-tune.

Report both. Coverage alone hides a model that detects everything with three false
positives per frame; precision/recall alone says nothing about the moment-to-moment
continuity the policy depends on.

## 2. Response time

Two intervals, deliberately separated.

```
decision_latency = t_decision − t_frame_captured
response_time    = t_ack − t_decision
```

- `decision_latency` is the model's fault if it is slow.
- `response_time` is the link's and the firmware's fault.

Reporting a single fused number lets a slow laptop masquerade as a slow traffic
controller. Also report the **lead time**: from first sighting of that pedestrian to
the request, which is how much warning the system actually gave the signal.

```
lead_time = t_decision − t_first_seen[track]
```

## 3. Unnecessary extension (the honest one)

An extension is **necessary** if, at the moment the *original* deadline would have
expired, at least one pedestrian was still inside the crosswalk with more than
`exit_tolerance_m` still to walk.

An extension is **unnecessary** if that is not true.

```
original_deadline = t_decision + remaining_s_at_decision
necessary         = ∃ track snapshot near original_deadline with fwd_m > 0.5 m
unnecessary_rate  = unnecessary / granted
```

Why this is not circular: the policy's own opinion is never consulted. The question
is a fact about the recording — *would somebody have been in the road?* — answered
from the track log with the policy switched off. A system that talks itself into
extensions gets caught by this, which is the point.

### The tolerance, and why it exists

`exit_tolerance_m = 0.5` matches the policy's own tolerance: a pedestrian within half
a metre of the far curb has effectively cleared it. Without a tolerance, a person
whose foot point is one pixel short of the kerb counts as "stranded", and every
extension looks necessary.

### What it does not measure

- Whether the pedestrian was *vulnerable*, only whether they were slow. A brisk
  walker who dawdles at the far curb produces a "necessary" extension by this
  definition. Fixing that needs the assistive-device classes (roadmap v0.3).
- Whether the extension was *sufficient*. A person still crossing after +7 s is a
  policy failure this metric does not capture; check it by looking at whether any
  track was still in the zone at the extended deadline.

## Counterfactual replay (policy design space)

The recorded `tracks` snapshots are enough to rerun the deterministic policy with
other thresholds, without a camera or board:

```bash
python eval/report.py runs/*.jsonl --out eval/report
```

This writes `report.json`, `report.md`, `report.html` and trade-off plots
(`tradeoff.png`, `delay.png`). Each variant is replayed through the same clamps:
at most `max_grants_per_cycle` grants per pedestrian phase, each at most `want_ms`,
refused inside the last 1.5 s, only in pedestrian phases. Variants include the
fixed-time baseline, current policy, speed floors 0.8/1.0/1.2 m/s, latency budgets
0.3/0.9/1.2 s, early margins 0/1.5 s, one grant per cycle, and a fixed +7 s ask.

Reported columns:

- `phases_needing_extension` — phases where a recorded track still had more than
  `exit_tolerance_m` left at the **unextended** deadline.
- `missed_phases` — needed phases that received no extension past the nominal
  deadline.
- `unnecessary_rate` — share of grants after which nobody was still crossing at the
  original deadline (same definition as the live metric).
- `added_delay_s` — total extension milliseconds granted across the log.
- `still_crossing_after_extension` — needed phases where a track was still in the
  crossing at the extended simulated deadline (extension too small / asked too late).

Limits of the replay: it observes tracks at the logged ~3 Hz snapshot rate, not
every frame; it assumes the recorded phase segment continues while a simulated
extension remains open; and it does not model link response latency. It is a design
comparison, not a replacement for closed-loop logs.

## Reproducing a number

```bash
python -m adaptive_crossing run --transport serial --source esp32
python -m adaptive_crossing replay runs/session-20261215-141233.jsonl
```

The log records the run's config (policy thresholds, crossing length, transport,
camera source), so a number can always be traced back to the settings that produced
it. The `outcomes` array in the replay output lists every extension with its
`still_crossing_at_original_deadline` flag, so any individual judgement can be audited
against the raw track snapshots.

## Reporting template

| Run | Frames | Coverage | Requests | Granted | Unnecessary | Mean response |
|---|---|---|---|---|---|---|
| fixed-time baseline | | n/a | 0 | 0 | n/a | n/a |
| dry run, clip A | | | | | | |
| closed loop, clip A | | | | | | |

The baseline row is not a formality: without it, "0 unnecessary extensions" and
"nobody ever needed one" look identical.
