"""Geometry tests: calibration, membership, and speed estimation."""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_crossing.zone import (
    CrosswalkZone,
    GroundPlane,
    SpeedEstimator,
    fit_homography,
    point_in_polygon,
)

# A trapezoid as a camera would see it: near edge wide, far edge narrow.
IMAGE_CORNERS = [[80, 470], [560, 470], [520, 300], [120, 300]]
GROUND_CORNERS = [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]


def plane() -> GroundPlane:
    return GroundPlane.from_corners(IMAGE_CORNERS, GROUND_CORNERS, crossing_length_m=4.0)


def test_homography_maps_calibration_points_exactly():
    h = fit_homography(IMAGE_CORNERS, GROUND_CORNERS)
    for (x, y), (u, v) in zip(IMAGE_CORNERS, GROUND_CORNERS):
        vec = h @ np.array([x, y, 1.0])
        assert vec[0] / vec[2] == pytest.approx(u, abs=1e-6)
        assert vec[1] / vec[2] == pytest.approx(v, abs=1e-6)


def test_homography_preserves_perspective_midpoint():
    # The image midpoint of the road is NOT the metric midpoint; the far half is
    # compressed by perspective. This test pins that behaviour down.
    ground = plane().to_ground(320.0, 385.0)
    assert 1.0 < ground[1] < 3.0


def test_degenerate_calibration_raises():
    collinear = [[0, 0], [10, 0], [20, 0], [30, 0]]
    with pytest.raises(ValueError):
        fit_homography(collinear, GROUND_CORNERS)


def test_forward_distance_shrinks_as_pedestrian_advances():
    p = plane()
    near = p.forward_metres(p.to_ground(320, 470))
    far = p.forward_metres(p.to_ground(320, 320))
    assert near > far
    assert far >= 0.0


def test_forward_distance_never_negative_past_the_far_curb():
    assert plane().forward_metres((3.0, 9.9)) == 0.0


def test_point_in_polygon_inside_and_outside():
    poly = np.array(IMAGE_CORNERS, dtype=float)
    assert point_in_polygon(320, 400, poly)
    assert not point_in_polygon(5, 400, poly)
    assert not point_in_polygon(320, 100, poly)


def test_zone_membership_and_distance_agree():
    zone = CrosswalkZone(polygon_px=np.array(IMAGE_CORNERS, dtype=float), ground=plane())
    assert zone.contains(320, 400)
    assert zone.forward_metres(320, 400) > 0.0
    assert not zone.contains(10, 10)


def test_speed_estimator_withholds_judgement_until_it_has_samples():
    est = SpeedEstimator(window_s=10.0, min_samples=5)
    for i in range(4):
        est.update(1, i * 0.1, (0.0, i * 0.1))
    assert est.speed(1) is None


def test_speed_estimator_recovers_known_speed():
    est = SpeedEstimator(window_s=10.0, min_samples=5)
    # 1.0 m/s along Y, sampled at 10 Hz.
    for i in range(12):
        est.update(1, i * 0.1, (2.0, i * 0.1))
    assert est.speed(1) == pytest.approx(1.0, abs=0.05)


def test_speed_estimator_ignores_a_single_jitter_spike():
    est = SpeedEstimator(window_s=10.0, min_samples=3)
    positions = [0.0, 0.1, 0.2, 5.0, 0.4, 0.5, 0.6, 0.7]
    for i, y in enumerate(positions):
        est.update(1, i * 0.1, (1.0, y))
    # The 4.8 m jump would dominate a mean; the median shrugs it off.
    assert est.speed(1) < 3.0


def test_speed_estimator_tracks_are_independent():
    est = SpeedEstimator(window_s=10.0, min_samples=3)
    for i in range(6):
        est.update(1, i * 0.1, (0.0, i * 0.1))
        est.update(2, i * 0.1, (0.0, i * 0.2))
    assert est.speed(1) == pytest.approx(1.0, abs=0.05)
    assert est.speed(2) == pytest.approx(2.0, abs=0.05)
    est.forget(1)
    assert est.speed(1) is None


def test_hesitation_detects_a_pause_over_net_displacement():
    est = SpeedEstimator(window_s=5.0, min_samples=3)
    for i in range(10):
        est.update(1, i * 0.2, (i * 0.2, 0.0))  # walking at 1 m/s
    assert not est.hesitating(1, 1.8)
    for i in range(10, 16):
        # Jittery in-place footsteps: segment speeds stay high, net motion zero.
        est.update(1, i * 0.2, (1.8 + 0.005 * (i % 2), 0.0))
    assert est.hesitating(1, 3.0)
