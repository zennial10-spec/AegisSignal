# Evaluation

Two different jobs live here, and they need different data.

## A. Detection quality (needs labelled frames)

```bash
python -m adaptive_crossing label --video clips/crossing-a.mp4 --stride 15
```

Opens a browser at `http://127.0.0.1:8100`:

- drag to draw a box, right-click a box to delete it, `S` to save, arrows to navigate
- pick the class from the dropdown — `person` for detection work, and `cane`,
  `crutch`, `wheelchair`, `walker` for the assistive-device training set

Output lands in `eval/labels/`:

```
eval/labels/frames/00000.jpg
eval/labels/labels/00000.txt     # class cx cy w h, normalised — standard YOLO
eval/labels/classes.txt
eval/labels/manifest.json        # source frame number and timestamp per kept frame
```

The format is the point: these annotations compute precision/recall **and** feed
`yolo train` later, with no conversion step.

Label a contiguous stretch of at least 30 seconds around a phase change — that is
where misses matter, not the quiet middle.

## B. Decision quality (needs session logs)

No labelling at all. Run the system and replay the log:

```bash
python -m adaptive_crossing run --transport dry_run --source file --file clips/crossing-a.mp4
python -m adaptive_crossing replay runs/session-20261215-141233.jsonl
```

`replay` reports coverage, response time, lead time, and the unnecessary-extension
count, all computed from the recorded track snapshots. See `docs/metrics.md` for the
exact definitions.

The useful comparison is the same clip run three ways:

| Run | What it proves |
|---|---|
| fixed-time baseline (no requests) | how many people would have been stranded |
| dry run | what the policy *would* have asked for |
| closed loop | what actually happened, including link latency |

## C. Counterfactual policy report (needs session logs)

```bash
python eval/report.py runs/session-20261216-*.jsonl --out eval/report
```

Replays the recorded track snapshots under a set of policy variants (fixed-time
baseline, speed floors, latency budgets, early margins, one grant per cycle, fixed
+7 s request) and writes `report.html`, `report.md`, `report.json`, and plots
`tradeoff.png` / `delay.png`. See `docs/metrics.md` for the column definitions and
the limits of replay. Use `--no-plots` on machines without matplotlib.

## D. Assistive-device fine-tune (labeler output -> aid detector)

The same labelled frames that measure detection quality train the v0.3 aid detector.
Label with `person` plus `cane`, `crutch`, `wheelchair`, `walker` where present, then:

```bash
cd pc
python tools/train_aids.py --labels ../eval/labels --out ../eval/aids_dataset --epochs 50
```

To prepare the YOLO dataset without training, add `--prepare-only`. The script splits
`images/train|val`, copies matching `labels/train|val`, writes `data.yaml` with the
five classes, and (unless `--prepare-only`) fine-tunes `yolov8n.pt`. Then set
`perception.aid_model: runs/aids/weights/best.pt` in `pc/config.yaml`; perception
attaches `mobility_hint` to each person whose box overlaps an aid box, and the policy
uses the per-class speed floor (`cane/crutch/walker 0.45 m/s`, `wheelchair 0.5 m/s`).

Measure precision/recall before and after on the same labelled frames:

```bash
python tools/eval_detector.py --labels ../eval/labels --weights yolov8n-pose.pt --out ../eval/detector_before.json
python tools/eval_detector.py --labels ../eval/labels --weights runs/aids/weights/best.pt --out ../eval/detector_after.json
```

Report held-out precision/recall from a separate stretch of video, not a random
frame split of the same clip. The counterfactual report then shows how many formerly
missed/insufficient phases carry an aid class with its conservative speed floor.

## E. Road-safety evidence and performance (no hardware required)

```bash
cd pc
python tools/benchmark.py --frames 40 --warmup 5 --vlm --out ../eval/benchmark.json
python tools/vlm_check.py --json
python tools/export_incidents.py runs/session-....jsonl --out incident-review.zip
```

`eval/benchmark.json` compares pose-only, every-frame vehicle inference and the
cadence-2 loop, plus local VLM latency. `docs/performance.md` explains the
measured speedup and why camera/link hardware remains the unmeasured live floor.

The incident ZIP contains `manifest.json` and hash-verified evidence JPEGs. It is
for human review only: no identity inference and no automatic authority report.
The session report (`/report` in the dashboard) shows safety counts, speed
statistics and evidence links; definitions are in `docs/metrics.md`.

## Keeping the repo clean

`runs/`, `*.jsonl`, `*.mp4` and `*.pt` are git-ignored. Commit clips only if they are
small and you have consent from anyone identifiable in them — for a school project,
prefer a clip of a mock crossing with a volunteer or an empty street.
