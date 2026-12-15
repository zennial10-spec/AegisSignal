"""Pedestrian detection, tracking and pose.

YOLOv8-pose does the whole job in one pass: it finds people (COCO class 0) and
returns 17 keypoints each. Tracking is delegated to Ultralytics' ByteTrack
integration, which keeps a stable ``track_id`` across frames — the id is what makes
"has this person been crossing for the last three seconds?" answerable at all.

The foot point is the average of the visible ankles, not the bottom of the bounding
box. A bbox bottom includes shadow and dragging heels and often sits a decimetre or
more past where the person actually contacts the road, which biases every distance
estimate in the same direction. Ankles cost one extra check and remove that bias.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PerceptionConfig

#: COCO keypoint indices we use.
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
#: An ankle below this confidence is ignored rather than trusted.
KEYPOINT_CONF = 0.3


@dataclass(frozen=True)
class PersonObservation:
    """One person in one frame, reduced to what the policy needs."""

    track_id: int
    foot_xy: tuple[float, float]
    confidence: float
    bbox: tuple[float, float, float, float]
    keypoints: np.ndarray | None = None
    #: True when the foot point came from ankles rather than the bbox bottom.
    foot_from_pose: bool = False

    @property
    def height_px(self) -> float:
        return self.bbox[3] - self.bbox[1]


def foot_point_from_keypoints(keypoints: np.ndarray | None) -> tuple[float, float] | None:
    """Ankle midpoint, or None when neither ankle is trustworthy."""
    if keypoints is None or len(keypoints) < 17:
        return None
    candidates = []
    for idx in (LEFT_ANKLE, RIGHT_ANKLE):
        x, y, conf = keypoints[idx][:3]
        if conf >= KEYPOINT_CONF and not (x == 0.0 and y == 0.0):
            candidates.append((float(x), float(y)))
    if not candidates:
        return None
    return (
        float(np.mean([p[0] for p in candidates])),
        float(np.mean([p[1] for p in candidates])),
    )


def foot_point(box: np.ndarray, keypoints: np.ndarray | None) -> tuple[tuple[float, float], bool]:
    """Prefer ankles; fall back to the bbox bottom centre."""
    posed = foot_point_from_keypoints(keypoints)
    if posed is not None:
        return posed, True
    x1, _, x2, y2 = box
    return (float((x1 + x2) / 2.0), float(y2)), False


class Perception:
    """Thin wrapper over Ultralytics; imported lazily so tests need no model."""

    def __init__(self, cfg: PerceptionConfig) -> None:
        self.cfg = cfg
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO  # heavy import, deferred

            self._model = YOLO(self.cfg.model)
        return self._model

    def _device(self):
        if self.cfg.device and self.cfg.device != "auto":
            return self.cfg.device
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover - torch missing
            return "cpu"

    def process(self, image: np.ndarray) -> list[PersonObservation]:
        """Detect + track + pose for one frame."""
        model = self._load()
        results = model.track(
            source=image,
            persist=True,
            classes=[0],  # person
            conf=self.cfg.conf,
            imgsz=self.cfg.imgsz,
            tracker=self.cfg.tracker,
            device=self._device(),
            verbose=False,
        )
        if not results:
            return []
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        kpts = (
            result.keypoints.data.cpu().numpy()
            if getattr(result, "keypoints", None) is not None
            else None
        )

        observations: list[PersonObservation] = []
        for i in range(len(xyxy)):
            if ids is None:
                # Tracker has not assigned ids yet (first frame of a track). We skip
                # rather than invent an id, because an invented id would look like a
                # brand-new pedestrian and pollute the "already asked" bookkeeping.
                continue
            person_kpts = kpts[i] if kpts is not None and i < len(kpts) else None
            point, from_pose = foot_point(xyxy[i], person_kpts)
            observations.append(
                PersonObservation(
                    track_id=int(ids[i]),
                    foot_xy=point,
                    confidence=float(confs[i]),
                    bbox=tuple(float(v) for v in xyxy[i]),  # type: ignore[arg-type]
                    keypoints=person_kpts,
                    foot_from_pose=from_pose,
                )
            )
        return observations
