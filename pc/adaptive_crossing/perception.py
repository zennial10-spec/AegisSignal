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

from dataclasses import dataclass, replace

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
    #: Detected assistive device: cane | crutch | wheelchair | walker (or None).
    mobility_hint: str | None = None

    @property
    def height_px(self) -> float:
        return self.bbox[3] - self.bbox[1]


#: Assistive-device class names emitted by the aid detector (see pc/tools/train_aids.py).
AID_CLASSES = ("cane", "crutch", "wheelchair", "walker")

#: COCO vehicle classes used by the road-safety advisory layer.
VEHICLE_CLASSES = ("bicycle", "car", "motorcycle", "bus", "truck")


@dataclass(frozen=True)
class VehicleObservation:
    """One vehicle in one frame, reduced to a ground-contact point and class."""

    track_id: int
    vehicle_class: str
    foot_xy: tuple[float, float]
    confidence: float
    bbox: tuple[float, float, float, float]


def attach_mobility_hints(
    observations: list[PersonObservation],
    aid_boxes: list[tuple[str, float, tuple[float, float, float, float]]],
    min_overlap: float = 0.2,
) -> list[PersonObservation]:
    """Attach the best-overlapping aid class to each person observation.

    ``aid_boxes`` is ``[(class_name, confidence, (x1, y1, x2, y2))]`` in pixels. An
    aid box normally sits mostly inside the person's bbox (a white cane may extend
    outside it), so overlap is scored as intersection / aid area and ties break on
    confidence. A person with no overlapping aid keeps ``mobility_hint=None``.
    """
    if not aid_boxes:
        return observations
    out: list[PersonObservation] = []
    for obs in observations:
        px1, py1, px2, py2 = obs.bbox
        # Expand the person slightly so a cane/crutch held out to the side still counts.
        pad_x = 0.25 * max(px2 - px1, 1.0)
        pad_y = 0.1 * max(py2 - py1, 1.0)
        bx1, by1, bx2, by2 = px1 - pad_x, py1 - pad_y, px2 + pad_x, py2
        best: tuple[float, float, str] | None = None
        for name, conf, box in aid_boxes:
            ax1, ay1, ax2, ay2 = box
            aid_area = max((ax2 - ax1) * (ay2 - ay1), 1.0)
            ix1, iy1 = max(bx1, ax1), max(by1, ay1)
            ix2, iy2 = min(bx2, ax2), min(by2, ay2)
            overlap = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0) / aid_area
            if overlap >= min_overlap and (
                best is None or (overlap, conf) > (best[0], best[1])
            ):
                best = (overlap, conf, name)
        if best is not None:
            out.append(replace(obs, mobility_hint=best[2]))
        else:
            out.append(obs)
    return out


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
        self._aid_model = None
        self._vehicle_model = None
        self._vehicle_failed = False
        self._night = False
        #: Set once if the optional vehicle detector cannot be loaded; controller logs it.
        self.vehicle_error: str | None = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO  # heavy import, deferred

            self._model = YOLO(self.cfg.model)
        return self._model

    def set_night_mode(self, night: bool) -> None:
        """Low light: optionally lower person confidence, never raise thresholds."""
        self._night = bool(night)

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
        conf = self.cfg.conf
        if self._night:
            conf = min(conf, self.cfg.night_conf)
        results = model.track(
            source=image,
            persist=True,
            classes=[0],  # person
            conf=conf,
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
        if observations and self.cfg.aid_model:
            observations = attach_mobility_hints(observations, self._aid_boxes(image))
        return observations

    def _load_vehicle_model(self):
        if self._vehicle_model is None:
            from ultralytics import YOLO

            self._vehicle_model = YOLO(self.cfg.vehicle_model)
        return self._vehicle_model

    def process_vehicles(self, image: np.ndarray) -> list[VehicleObservation]:
        """Detect + track road vehicles with the optional COCO model.

        A missing or unloadable model disables vehicle monitoring for the session
        instead of stopping the pedestrian crossing loop; ``vehicle_error`` carries
        the reason for one log entry.
        """
        if not self.cfg.vehicle_model or self._vehicle_failed:
            return []
        try:
            model = self._load_vehicle_model()
            names = model.names
            name_by_id = (
                {int(k): str(v).lower() for k, v in names.items()}
                if isinstance(names, dict)
                else {int(i): str(v).lower() for i, v in enumerate(names)}
            )
            class_ids = [idx for idx, name in name_by_id.items() if name in VEHICLE_CLASSES]
            results = model.track(
                source=image,
                persist=True,
                classes=class_ids,
                conf=self.cfg.vehicle_conf,
                imgsz=self.cfg.imgsz,
                tracker=self.cfg.tracker,
                device=self._device(),
                verbose=False,
            )
        except Exception as exc:  # optional layer: cannot take the controller down
            self.vehicle_error = str(exc)
            self._vehicle_failed = True
            return []
        if not results:
            return []
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return []
        ids = boxes.id.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        out: list[VehicleObservation] = []
        for i in range(len(xyxy)):
            name = name_by_id.get(int(classes[i]))
            if name not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            out.append(
                VehicleObservation(
                    track_id=int(ids[i]),
                    vehicle_class=name,
                    foot_xy=((x1 + x2) / 2.0, y2),
                    confidence=float(confs[i]),
                    bbox=(x1, y1, x2, y2),
                )
            )
        return out

    def _aid_boxes(self, image: np.ndarray) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        """Run the optional assistive-device detector and return known aid boxes."""
        if self._aid_model is None:
            from ultralytics import YOLO

            self._aid_model = YOLO(self.cfg.aid_model)
        results = self._aid_model.predict(
            source=image,
            conf=self.cfg.aid_conf,
            device=self._device(),
            verbose=False,
        )
        if not results:
            return []
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        names = self._aid_model.names
        out: list[tuple[str, float, tuple[float, float, float, float]]] = []
        for box, conf, cls in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy().astype(int),
        ):
            name = names.get(int(cls), str(cls)) if isinstance(names, dict) else names[int(cls)]
            name = str(name).lower()
            if name in AID_CLASSES:
                out.append(
                    (
                        name,
                        float(conf),
                        (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    )
                )
        return out
