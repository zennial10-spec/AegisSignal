"""Assistive-device dataset preparation (no training, no ultralytics required)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tools.train_aids import prepare_dataset


def _fake_labeled_dir(root: Path, count: int = 5) -> Path:
    frames = root / "frames"
    labels = root / "labels"
    frames.mkdir(parents=True)
    labels.mkdir(parents=True)
    for i in range(count):
        (frames / f"{i:05d}.jpg").write_bytes(b"jpeg")
        (labels / f"{i:05d}.txt").write_text(
            f"0 {0.2 + i * 0.01:.6f} 0.5 0.1 0.2\n1 0.5 0.5 0.05 0.1\n", encoding="utf-8"
        )
    (root / "classes.txt").write_text("person\ncane\ncrutch\nwheelchair\nwalker\n", encoding="utf-8")
    return root


def test_prepare_dataset_splits_pairs_and_writes_data_yaml(tmp_path):
    labels_dir = _fake_labeled_dir(tmp_path / "labels_out")
    out = tmp_path / "aids_dataset"
    info = prepare_dataset(labels_dir, out, val_fraction=0.2, seed=0)
    assert info["train"] == 4 and info["val"] == 1
    assert Path(info["data_yaml"]).exists()
    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data["nc"] == 5
    assert data["names"] == ["person", "cane", "crutch", "wheelchair", "walker"]
    assert data["train"] == "images/train" and data["val"] == "images/val"
    train_images = list((out / "images" / "train").glob("*.jpg"))
    val_images = list((out / "images" / "val").glob("*.jpg"))
    assert len(train_images) == 4 and len(val_images) == 1
    # Every copied image has its matching YOLO label next to it in the split.
    for split in ("train", "val"):
        for image in (out / "images" / split).glob("*.jpg"):
            assert (out / "labels" / split / (image.stem + ".txt")).exists()
    # Deterministic split for a given seed.
    out2 = tmp_path / "aids_dataset2"
    prepare_dataset(labels_dir, out2, val_fraction=0.2, seed=0)
    assert sorted(p.name for p in (out2 / "images" / "val").iterdir()) == sorted(
        p.name for p in (out / "images" / "val").iterdir()
    )


def test_detector_matching_is_one_to_one_and_class_aware():
    from tools.eval_detector import match_counts, summarize_counts

    gts = [
        {"cls": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
        {"cls": 0, "x1": 100, "y1": 100, "x2": 110, "y2": 110},
        {"cls": 1, "x1": 50, "y1": 50, "x2": 60, "y2": 60},
    ]
    preds = [
        {"cls": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "conf": 0.9},
        {"cls": 0, "x1": 1, "y1": 1, "x2": 11, "y2": 11, "conf": 0.8},  # duplicate FP
        {"cls": 0, "x1": 50, "y1": 50, "x2": 60, "y2": 60, "conf": 0.7},  # wrong class FP
    ]
    counts = match_counts(preds, gts)
    assert counts[0] == {"tp": 1, "fp": 2, "fn": 1}
    assert counts[1] == {"tp": 0, "fp": 0, "fn": 1}
    summary = summarize_counts(counts)
    assert summary["tp"] == 1 and summary["fp"] == 2 and summary["fn"] == 2
    assert summary["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["recall"] == pytest.approx(1 / 3, abs=1e-4)


def test_prepare_dataset_handles_single_frame_and_missing_dir(tmp_path):
    labels_dir = _fake_labeled_dir(tmp_path / "labels_out", count=1)
    info = prepare_dataset(labels_dir, tmp_path / "ds")
    assert info["train"] == 1 and info["val"] == 0
    with pytest.raises(FileNotFoundError):
        prepare_dataset(tmp_path / "nope", tmp_path / "ds2")
    empty = tmp_path / "empty"
    (empty / "frames").mkdir(parents=True)
    (empty / "labels").mkdir(parents=True)
    with pytest.raises(ValueError):
        prepare_dataset(empty, tmp_path / "ds3")
