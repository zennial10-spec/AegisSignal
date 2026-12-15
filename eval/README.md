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

## Keeping the repo clean

`runs/`, `*.jsonl`, `*.mp4` and `*.pt` are git-ignored. Commit clips only if they are
small and you have consent from anyone identifiable in them — for a school project,
prefer a clip of a mock crossing with a volunteer or an empty street.
