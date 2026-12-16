"""Precision/recall for a detector or fine-tuned aid model on labelled frames.

Run before and after a fine-tune against the same labelled clip stretch:

    python tools/eval_detector.py --labels ../eval/labels --weights yolov8n-pose.pt \\
        --out ../eval/detector_before.json
    python tools/eval_detector.py --labels ../eval/labels --weights runs/aids/weights/best.pt \\
        --out ../eval/detector_after.json

The matcher is one-to-one greedily by confidence, IoU >= 0.5, class-aware. Pure
matching functions are unit tested; the CLI needs ultralytics + opencv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaptive_crossing.labeler import CLASSES  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    if inter <= 0:
        return 0.0
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_counts(
    predictions: list[dict],
    ground_truths: list[dict],
    iou_threshold: float = 0.5,
) -> dict[int, dict[str, int]]:
    """Greedy one-to-one matching per class. Box dicts: cls,x1,y1,x2,y2[,conf]."""
    classes = {int(p["cls"]) for p in predictions} | {int(g["cls"]) for g in ground_truths}
    counts: dict[int, dict[str, int]] = {}
    for cls in classes:
        preds = sorted(
            (p for p in predictions if int(p["cls"]) == cls),
            key=lambda p: float(p.get("conf", 1.0)),
            reverse=True,
        )
        gts = [g for g in ground_truths if int(g["cls"]) == cls]
        matched: set[int] = set()
        tp = 0
        for pred in preds:
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(gts):
                if j in matched:
                    continue
                iou = box_iou(
                    (float(pred["x1"]), float(pred["y1"]), float(pred["x2"]), float(pred["y2"])),
                    (float(gt["x1"]), float(gt["y1"]), float(gt["x2"]), float(gt["y2"])),
                )
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= iou_threshold:
                matched.add(best_j)
                tp += 1
        counts[cls] = {
            "tp": tp,
            "fp": len(preds) - tp,
            "fn": len(gts) - len(matched),
        }
    return counts


def summarize_counts(counts: dict[int, dict[str, int]], classes: list[str] | None = None) -> dict:
    classes = classes or list(CLASSES)
    total_tp = sum(v["tp"] for v in counts.values())
    total_fp = sum(v["fp"] for v in counts.values())
    total_fn = sum(v["fn"] for v in counts.values())
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else None
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else None
    per_class = {}
    for cls, v in sorted(counts.items()):
        name = classes[cls] if 0 <= cls < len(classes) else str(cls)
        p = v["tp"] / (v["tp"] + v["fp"]) if v["tp"] + v["fp"] else None
        r = v["tp"] / (v["tp"] + v["fn"]) if v["tp"] + v["fn"] else None
        per_class[name] = {**v, "precision": p, "recall": r}
    return {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "f1": None
        if not precision or not recall
        else round(2 * precision * recall / (precision + recall), 4),
        "classes": per_class,
    }


def _read_classes(labels_dir: Path) -> list[str]:
    path = labels_dir / "classes.txt"
    if path.exists():
        names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names
    return list(CLASSES)


def _gt_boxes(label_path: Path, width: int, height: int) -> list[dict]:
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, cx, cy, w, h = (float(v) for v in parts[:5])
        boxes.append(
            {
                "cls": int(cls),
                "x1": (cx - w / 2) * width,
                "y1": (cy - h / 2) * height,
                "x2": (cx + w / 2) * width,
                "y2": (cy + h / 2) * height,
            }
        )
    return boxes


def evaluate_dataset(
    labels_dir: str | Path,
    weights: str,
    conf: float = 0.25,
    imgsz: int = 640,
    device: str | None = None,
    iou_threshold: float = 0.5,
) -> dict:
    import cv2
    from ultralytics import YOLO

    root = Path(labels_dir)
    classes = _read_classes(root)
    name_to_id = {name.lower(): i for i, name in enumerate(classes)}
    model = YOLO(weights)
    raw_names = model.names
    model_names = (
        raw_names if isinstance(raw_names, dict) else {i: n for i, n in enumerate(raw_names)}
    )
    model_names = {int(k): str(v).lower() for k, v in model_names.items()}

    combined: dict[int, dict[str, int]] = {}
    frames = 0
    for image_path in sorted((root / "frames").iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        label_path = root / "labels" / (image_path.stem + ".txt")
        if not label_path.exists():
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        gts = _gt_boxes(label_path, width, height)
        kwargs = dict(source=image, conf=conf, imgsz=imgsz, verbose=False)
        if device is not None:
            kwargs["device"] = device
        results = model.predict(**kwargs)
        preds: list[dict] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            for box, score, cls in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy().astype(int),
            ):
                name = model_names.get(int(cls), str(cls))
                if name not in name_to_id:
                    continue  # class outside the labelled taxonomy (e.g. car)
                preds.append(
                    {
                        "cls": name_to_id[name],
                        "conf": float(score),
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                    }
                )
        counts = match_counts(preds, gts, iou_threshold)
        for cls, values in counts.items():
            acc = combined.setdefault(cls, {"tp": 0, "fp": 0, "fn": 0})
            for key in ("tp", "fp", "fn"):
                acc[key] += values[key]
        frames += 1
    summary = summarize_counts(combined, classes)
    summary.update({"weights": str(weights), "frames": frames, "conf": conf, "iou": iou_threshold})
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", default="eval/labels")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="JSON output path")
    args = parser.parse_args(argv)

    summary = evaluate_dataset(
        args.labels, args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device
    )
    text = json.dumps(summary, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    p = "n/a" if summary["precision"] is None else f"{summary['precision']:.3f}"
    r = "n/a" if summary["recall"] is None else f"{summary['recall']:.3f}"
    print(f"frames {summary['frames']}  precision {p}  recall {r}  tp {summary['tp']} fp {summary['fp']} fn {summary['fn']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
