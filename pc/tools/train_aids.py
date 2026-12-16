"""Prepare the assistive-device dataset and fine-tune YOLOv8 on it.

The frame labeler (``python -m adaptive_crossing label``) writes standard YOLO
labels whose classes are:

    0 person, 1 cane, 2 crutch, 3 wheelchair, 4 walker

This tool splits those annotated frames into ``images/train`` / ``images/val`` and
``labels/train`` / ``labels/val``, writes a ``data.yaml``, and optionally runs
Ultralytics training. The resulting weights can be dropped into ``perception.aid_model``
in config.yaml; perception then attaches ``mobility_hint`` to any person whose box
overlaps an aid class, and the policy uses the per-class speed floors.

Typical flow:

    python -m adaptive_crossing label --video clips/crossing.mp4 --stride 15
    python tools/train_aids.py --labels eval/labels --out eval/aids_dataset --epochs 50
    # then set perception.aid_model: runs/aids/weights/best.pt in config.yaml

A small dataset (100-200 labelled frames) is enough for a first fine-tune because
the aid classes are visually distinct and the task is a coarse detector, not pose.
Report precision/recall on a held-out stretch of the clip, not the validation split
if the split is random frames from the same clip.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaptive_crossing.labeler import CLASSES  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_pairs(labels_dir: Path) -> list[tuple[Path, Path]]:
    frames_dir = labels_dir / "frames"
    labels_sub = labels_dir / "labels"
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"{frames_dir} not found; run the frame labeler first")
    pairs: list[tuple[Path, Path]] = []
    for image in sorted(frames_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        label = labels_sub / (image.stem + ".txt")
        if label.exists():
            pairs.append((image, label))
    if not pairs:
        raise ValueError(f"no labelled image/label pairs in {labels_dir}")
    return pairs


def _read_classes(labels_dir: Path) -> list[str]:
    classes_file = labels_dir / "classes.txt"
    if classes_file.exists():
        names = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names
    return list(CLASSES)


def prepare_dataset(
    labels_dir: str | Path,
    out_dir: str | Path,
    val_fraction: float = 0.2,
    seed: int = 0,
) -> dict:
    """Split labelled frames into a YOLO detection dataset and write data.yaml."""
    labels_path = Path(labels_dir)
    out = Path(out_dir)
    pairs = _find_pairs(labels_path)
    classes = _read_classes(labels_path)

    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    n_val = 0
    if len(pairs) >= 2 and val_fraction > 0:
        n_val = min(max(1, int(round(len(pairs) * val_fraction))), len(pairs) - 1)
    val_indices = set(order[:n_val])

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    for index, (image, label) in enumerate(pairs):
        split = "val" if index in val_indices else "train"
        shutil.copy2(image, out / "images" / split / image.name)
        shutil.copy2(label, out / "labels" / split / (image.stem + ".txt"))
        counts[split] += 1

    data = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": classes,
    }
    import yaml

    data_yaml = out / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (out / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    return {
        "data_yaml": str(data_yaml),
        "classes": classes,
        "train": counts["train"],
        "val": counts["val"],
    }


def train_aids(
    data_yaml: str | Path,
    model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    project: str | Path = "runs",
    name: str = "aids",
    device: str | None = None,
):
    """Fine-tune a YOLO detector on the prepared aid dataset."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional heavy dependency
        raise RuntimeError("ultralytics is required for training") from exc

    yolo = YOLO(model)
    kwargs = dict(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        project=str(project),
        name=name,
        pretrained=True,
        plots=True,
    )
    if device is not None:
        kwargs["device"] = device
    yolo.train(**kwargs)
    best = Path(project) / name / "weights" / "best.pt"
    return best if best.exists() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare/fine-tune assistive-device detector")
    parser.add_argument("--labels", default="eval/labels", help="labeler output directory")
    parser.add_argument("--out", default="eval/aids_dataset", help="prepared dataset directory")
    parser.add_argument("--model", default="yolov8n.pt", help="base checkpoint")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true", help="reuse existing data.yaml")
    parser.add_argument("--device", default=None, help="cpu | cuda:0 | 0")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="aids")
    args = parser.parse_args(argv)

    dataset = Path(args.out)
    data_yaml = dataset / "data.yaml"
    if not args.train_only:
        info = prepare_dataset(args.labels, dataset, args.val_fraction, args.seed)
        print(
            f"prepared dataset: {info['train']} train / {info['val']} val frames,"
            f" classes {info['classes']} -> {info['data_yaml']}"
        )
    elif not data_yaml.exists():
        print(f"{data_yaml} not found; run without --train-only first", file=sys.stderr)
        return 2

    if args.prepare_only:
        print("prepare-only: skipping training")
        return 0

    best = train_aids(
        data_yaml,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        device=args.device,
    )
    print(f"training complete; best weights: {best}" if best else "training finished (no best.pt found)")
    print(f"Set perception.aid_model: {best} in pc/config.yaml to enable aid hints.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
