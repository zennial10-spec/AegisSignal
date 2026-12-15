"""Label conversion tests.

The labeler's value depends on its output being exactly what ``yolo train`` expects,
so the format is pinned here rather than trusted.
"""

from __future__ import annotations

import pytest

from adaptive_crossing.labeler import CLASSES, from_yolo, to_yolo


def test_person_class_is_id_zero():
    # Detection-quality work uses class 0; the assistive-device classes follow it.
    assert CLASSES[0] == "person"
    assert CLASSES == ["person", "cane", "crutch", "wheelchair", "walker"]


def test_box_is_normalised_to_the_image():
    text = to_yolo([{"cls": 0, "x1": 100, "y1": 50, "x2": 300, "y2": 250}], 640, 480)
    cls, cx, cy, w, h = (float(v) for v in text.split())
    assert cls == 0
    assert cx == pytest.approx(200 / 640)
    assert cy == pytest.approx(150 / 480)
    assert w == pytest.approx(200 / 640)
    assert h == pytest.approx(200 / 480)


def test_round_trip_preserves_geometry():
    boxes = [
        {"cls": 0, "x1": 10, "y1": 20, "x2": 110, "y2": 220},
        {"cls": 3, "x1": 400, "y1": 300, "x2": 480, "y2": 460},
    ]
    restored = from_yolo(to_yolo(boxes, 640, 480), 640, 480)
    assert len(restored) == 2
    for original, back in zip(boxes, restored):
        assert back["cls"] == original["cls"]
        for key in ("x1", "y1", "x2", "y2"):
            assert back[key] == pytest.approx(original[key], abs=0.01)


def test_reversed_drag_is_normalised():
    # A box drawn bottom-right to top-left must still be a valid positive-size box.
    text = to_yolo([{"cls": 0, "x1": 300, "y1": 250, "x2": 100, "y2": 50}], 640, 480)
    _, cx, cy, w, h = (float(v) for v in text.split())
    assert w > 0 and h > 0
    assert cx == pytest.approx(200 / 640)


def test_empty_frame_writes_empty_file():
    assert to_yolo([], 640, 480) == ""


def test_blank_lines_are_ignored_on_read():
    assert from_yolo("\n\n", 640, 480) == []
