"""Crosswalk geometry: is this point inside the crossing, and how far to go?

Two jobs, both grounded in the same idea — a camera pixel is only meaningful once
it is mapped onto the road surface:

* membership: is a pedestrian foot point inside the painted crosswalk polygon?
* distance: how many metres do they still have to walk to leave it?

The mapping is a planar homography fitted from four points whose ground coordinates
were measured with a tape. Four points is enough for an exact solve, which keeps the
calibration procedure something you can explain in a report and redo in a minute.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np


def point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    """Ray-casting test. ``polygon`` is (N, 2) in image pixels."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Exact 3x3 homography mapping four ``src`` points onto four ``dst`` points.

    Solves the eight unknowns of the projective transform with h33 fixed to 1.
    Raises if the four points are degenerate (three of them collinear), which would
    otherwise silently produce a nonsense mapping and bogus distance estimates.
    """
    src = np.asarray(src, dtype=float).reshape(-1, 2)
    dst = np.asarray(dst, dtype=float).reshape(-1, 2)
    if len(src) != 4 or len(dst) != 4:
        raise ValueError("homography needs exactly four point correspondences")

    rows: list[list[float]] = []
    rhs: list[float] = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)

    matrix = np.array(rows, dtype=float)
    if abs(np.linalg.det(matrix)) < 1e-9:
        raise ValueError("degenerate calibration points; pick four spread-out corners")
    h = np.linalg.solve(matrix, np.array(rhs, dtype=float))
    return np.append(h, 1.0).reshape(3, 3)


@dataclass(frozen=True)
class GroundPlane:
    """Calibrated mapping from image pixels to metres on the road surface.

    Ground coordinates are ``X`` across the road and ``Y`` along the crossing, with
    ``Y = 0`` at the near curb. A pedestrian's remaining walk is therefore
    ``crossing_length_m - Y``.
    """

    homography: np.ndarray
    crossing_length_m: float

    @classmethod
    def from_corners(
        cls,
        image_points: list[list[float]],
        ground_points: list[list[float]],
        crossing_length_m: float,
    ) -> GroundPlane:
        return cls(fit_homography(image_points, ground_points), crossing_length_m)

    def to_ground(self, x: float, y: float) -> tuple[float, float]:
        vec = self.homography @ np.array([x, y, 1.0])
        if abs(vec[2]) < 1e-9:
            raise ValueError("point maps to infinity; check calibration")
        return float(vec[0] / vec[2]), float(vec[1] / vec[2])

    def forward_metres(self, ground: tuple[float, float]) -> float:
        """Distance still to walk before leaving the crossing on the far side."""
        return max(self.crossing_length_m - ground[1], 0.0)


class SpeedEstimator:
    """Robust walking-speed estimate per track, on the ground plane.

    Median of consecutive-segment speeds over a short window. The mean would be
    dragged around by the keypoint jitter that dominates a foot-point that moves a
    few pixels per frame; the median ignores the worst of it. Estimates are withheld
    until enough samples exist, and the policy treats "unknown" conservatively.
    """

    def __init__(self, window_s: float = 0.5, min_samples: int = 5) -> None:
        self.window_s = window_s
        self.min_samples = min_samples
        self._samples: dict[int, deque[tuple[float, float, float]]] = defaultdict(
            lambda: deque(maxlen=120)
        )

    def update(self, track_id: int, t_s: float, ground: tuple[float, float]) -> None:
        samples = self._samples[track_id]
        samples.append((t_s, ground[0], ground[1]))
        cutoff = t_s - self.window_s
        while len(samples) > 2 and samples[0][0] < cutoff:
            samples.popleft()

    def speed(self, track_id: int) -> float | None:
        samples = self._samples.get(track_id)
        if not samples or len(samples) < self.min_samples:
            return None
        speeds: list[float] = []
        for (t0, x0, y0), (t1, x1, y1) in zip(samples, list(samples)[1:]):
            dt = t1 - t0
            if dt <= 1e-3:
                continue
            speeds.append(float(np.hypot(x1 - x0, y1 - y0)) / dt)
        if not speeds:
            return None
        return float(np.median(speeds))

    def hesitating(
        self, track_id: int, now: float, window_s: float = 0.6, threshold_mps: float = 0.25
    ) -> bool:
        """True when net motion over the last fraction of a second is nearly zero.

        Median segment speed can stay high while a pedestrian pauses (jittery
        in-place steps look fast between frames); net displacement over a window
        exposes the stop. The policy then plans at the conservative floor.
        """
        samples = [s for s in self._samples.get(track_id, ()) if s[0] >= now - window_s]
        if len(samples) < 2:
            return False
        t0, x0, y0 = samples[0]
        t1, x1, y1 = samples[-1]
        dt = t1 - t0
        if dt < 0.25:
            return False
        return float(np.hypot(x1 - x0, y1 - y0)) / dt < threshold_mps

    def forget(self, track_id: int) -> None:
        self._samples.pop(track_id, None)


@dataclass(frozen=True)
class CrosswalkZone:
    """The crosswalk polygon plus the ground plane it sits on."""

    polygon_px: np.ndarray
    ground: GroundPlane

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon_px)

    def ground_of(self, x: float, y: float) -> tuple[float, float]:
        return self.ground.to_ground(x, y)

    def forward_metres(self, x: float, y: float) -> float:
        return self.ground.forward_metres(self.ground.to_ground(x, y))

    @property
    def centroid(self) -> tuple[float, float]:
        centre = self.polygon_px.mean(axis=0)
        return float(centre[0]), float(centre[1])
