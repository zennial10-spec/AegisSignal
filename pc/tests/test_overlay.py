"""Overlay tests: the live view must show the pose the policy is using."""

from __future__ import annotations

import numpy as np

from adaptive_crossing.config import load
from adaptive_crossing.overlay import annotate
from adaptive_crossing.perception import PersonObservation


def _observation(keypoints: np.ndarray | None) -> PersonObservation:
    return PersonObservation(
        track_id=7,
        foot_xy=(160.0, 240.0),  # outside the default crosswalk polygon
        confidence=0.9,
        bbox=(100.0, 100.0, 220.0, 240.0),
        keypoints=keypoints,
    )


def _skeleton_interior_pixels(rendered: np.ndarray) -> int:
    # Inside the bbox, away from its border and the foot marker.
    interior = rendered[108:232, 108:212]
    return int(np.count_nonzero(interior))


def test_skeleton_is_drawn_for_visible_keypoints():
    keypoints = np.zeros((17, 3), dtype=np.float32)
    for i in range(17):
        keypoints[i] = (160, 110 + i * 7, 0.9)
    rendered = annotate(
        np.zeros((480, 640, 3), dtype=np.uint8), [_observation(keypoints)], load().zone(), None
    )
    assert _skeleton_interior_pixels(rendered) > 100


def test_low_confidence_keypoints_are_not_drawn():
    keypoints = np.zeros((17, 3), dtype=np.float32)
    for i in range(17):
        keypoints[i] = (160, 110 + i * 7, 0.05)
    rendered = annotate(
        np.zeros((480, 640, 3), dtype=np.uint8), [_observation(keypoints)], load().zone(), None
    )
    assert _skeleton_interior_pixels(rendered) == 0


def test_missing_keypoints_do_not_break_rendering():
    rendered = annotate(
        np.zeros((480, 640, 3), dtype=np.uint8), [_observation(None)], load().zone(), None
    )
    assert _skeleton_interior_pixels(rendered) == 0
