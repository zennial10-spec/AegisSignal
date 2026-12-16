"""Frame annotation for the live view.

Drawing is deliberately plain: the point of the picture is to let a person check
that the system is looking at the right pixels and reaching the right conclusion, not
to look impressive. If the crosswalk polygon is in the wrong place, that must be
obvious at a glance.
"""

from __future__ import annotations

import cv2
import numpy as np

from .perception import KEYPOINT_CONF, PersonObservation, VehicleObservation
from .policy import Decision
from .protocol import PhaseState
from .zone import CrosswalkZone

#: COCO-17 skeleton, matching YOLOv8-pose keypoint indices.
SKELETON_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

GREEN = (80, 220, 120)
RED = (70, 70, 235)
AMBER = (60, 190, 245)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
CYAN = (230, 210, 80)

#: Colour per phase, for the banner.
PHASE_COLOURS = {
    "VEH_GREEN": GREEN,
    "VEH_YELLOW": AMBER,
    "ALL_RED": RED,
    "PED_GREEN": GREEN,
    "PED_CLEARANCE": AMBER,
}


def _banner(
    image: np.ndarray,
    state: PhaseState | None,
    decision: Decision | None,
    night: bool = False,
    emergency: bool = False,
) -> None:
    height, width = image.shape[:2]
    cv2.rectangle(image, (0, 0), (width, 46), (28, 28, 32), -1)

    if state is None:
        cv2.putText(image, "NO LINK - fixed timing", (12, 31), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, RED, 2, cv2.LINE_AA)
        if night:
            cv2.putText(image, "NIGHT", (width - 84, 31), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, AMBER, 2, cv2.LINE_AA)
        return

    colour = PHASE_COLOURS.get(state.phase, WHITE)
    label = f"{state.phase}  {state.end_in_s:4.1f}s"
    cv2.putText(image, label, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, 2,
                cv2.LINE_AA)

    detail = f"cycle {state.cycle}"
    if state.ext_ms:
        detail += f"  +{state.ext_ms / 1000:.0f}s granted"
    if not state.pc_link:
        detail += "  PC LINK LOST"
    cv2.putText(image, detail, (250, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1,
                cv2.LINE_AA)
    if night:
        cv2.putText(image, "NIGHT", (width - 84, 31), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, AMBER, 2, cv2.LINE_AA)
    if emergency:
        cv2.putText(image, "EMERGENCY VEHICLE ALERT - advisory only, signal unchanged",
                    (12, height - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2, cv2.LINE_AA)

    if decision is not None and decision.request:
        text = f"EXTEND +{decision.want_ms / 1000:.0f}s  {decision.reason}"
        cv2.putText(image, text, (12, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    AMBER, 1, cv2.LINE_AA)


def _draw_skeleton(canvas: np.ndarray, keypoints: np.ndarray | None, colour) -> None:
    """Draw confident pose keypoints and the bones between them."""
    if keypoints is None or len(keypoints) < 17:
        return
    points: list[tuple[int, int] | None] = []
    for i in range(17):
        x, y, conf = keypoints[i][:3]
        if conf >= KEYPOINT_CONF and not (x == 0.0 and y == 0.0):
            points.append((int(x), int(y)))
        else:
            points.append(None)
    for a, b in SKELETON_EDGES:
        if points[a] is not None and points[b] is not None:
            cv2.line(canvas, points[a], points[b], colour, 2, cv2.LINE_AA)
    for point in points:
        if point is not None:
            cv2.circle(canvas, point, 3, colour, -1, cv2.LINE_AA)


def annotate(
    image: np.ndarray,
    observations: list[PersonObservation],
    zone: CrosswalkZone,
    state: PhaseState | None,
    decision: Decision | None = None,
    vehicles: list[VehicleObservation] | None = None,
    vehicle_speeds: dict[int, float] | None = None,
    night: bool = False,
    emergency: bool = False,
) -> np.ndarray:
    """Return an annotated copy; never mutates the frame being analysed."""
    canvas = image.copy()

    cv2.polylines(canvas, [zone.polygon_px.astype(np.int32)], True, AMBER, 2)
    centre = zone.centroid
    cv2.putText(canvas, "crosswalk", (int(centre[0]) - 40, int(centre[1])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, AMBER, 1, cv2.LINE_AA)

    at_risk = set(decision.at_risk) if decision is not None else set()

    for obs in observations:
        x1, y1, x2, y2 = (int(v) for v in obs.bbox)
        inside = zone.contains(*obs.foot_xy)
        colour = RED if obs.track_id in at_risk else (GREEN if inside else GREY)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
        _draw_skeleton(canvas, obs.keypoints, colour)

        fx, fy = (int(v) for v in obs.foot_xy)
        cv2.circle(canvas, (fx, fy), 4, colour, -1)

        label = f"#{obs.track_id}"
        if inside:
            label += f" {zone.forward_metres(*obs.foot_xy):.1f}m left"
        cv2.putText(canvas, label, (x1, max(y1 - 8, 60)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, colour, 1, cv2.LINE_AA)

    for vehicle in vehicles or ():
        x1, y1, x2, y2 = (int(v) for v in vehicle.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), CYAN, 2)
        fx, fy = (int(v) for v in vehicle.foot_xy)
        cv2.circle(canvas, (fx, fy), 4, CYAN, -1)
        label = f"#{vehicle.track_id} {vehicle.vehicle_class}"
        speed = None if vehicle_speeds is None else vehicle_speeds.get(vehicle.track_id)
        if speed is not None:
            label += f" {speed * 3.6:.0f} km/h"
        cv2.putText(canvas, label, (x1, max(y1 - 8, 60)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, CYAN, 1, cv2.LINE_AA)

    _banner(canvas, state, decision, night=night, emergency=emergency)
    return canvas


def to_jpeg(image: np.ndarray, quality: int = 75) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buffer.tobytes()
