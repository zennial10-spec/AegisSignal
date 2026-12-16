"""Calibration helpers for the dashboard wizard.

Four clicked image corners (near-left, near-right, far-right, far-left) plus two
tape measurements (width across the crossing, length curb to curb) fully define the
ground homography. The same numbers are written back into config.yaml, with the
other sections left as the user wrote them (including comments outside the
calibration block).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml

from .zone import fit_homography


def build_calibration(
    image_corners: list[list[float]],
    crossing_width_m: float,
    crossing_length_m: float,
    width_px: int | None = None,
    height_px: int | None = None,
) -> dict:
    """Validate a wizard payload and return the calibration block for YAML."""
    if len(image_corners) != 4:
        raise ValueError("click exactly four corners: near-left, near-right, far-right, far-left")
    corners: list[list[float]] = []
    for raw in image_corners:
        if len(raw) != 2:
            raise ValueError("each corner needs x and y pixel coordinates")
        x, y = float(raw[0]), float(raw[1])
        if not np.isfinite(x) or not np.isfinite(y):
            raise ValueError("corner coordinates must be finite numbers")
        if width_px is not None and not (0 <= x <= width_px):
            raise ValueError(f"corner x={x:.0f} is outside the {width_px}px frame")
        if height_px is not None and not (0 <= y <= height_px):
            raise ValueError(f"corner y={y:.0f} is outside the {height_px}px frame")
        corners.append([round(x, 2), round(y, 2)])

    width_m = float(crossing_width_m)
    length_m = float(crossing_length_m)
    if not np.isfinite(width_m) or width_m <= 0:
        raise ValueError("crossing width must be a positive number of metres")
    if not np.isfinite(length_m) or length_m <= 0:
        raise ValueError("crossing length must be a positive number of metres")

    polygon = np.array(corners, dtype=float)
    x = polygon[:, 0]
    y = polygon[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < 400.0:
        raise ValueError("the four corners enclose too little image area; click the real corners")

    ground = [
        [0.0, 0.0],
        [round(width_m, 3), 0.0],
        [round(width_m, 3), round(length_m, 3)],
        [0.0, round(length_m, 3)],
    ]
    try:
        fit_homography(corners, ground)
    except ValueError as exc:
        raise ValueError(f"calibration points are degenerate: {exc}") from exc

    desc = [list(p) for p in corners]
    return {
        "crossing_length_m": round(length_m, 3),
        "crosswalk_polygon": desc,
        "image_corners": [list(p) for p in corners],
        "ground_corners": ground,
        "crossing_width_m": round(width_m, 3),
    }


def _yaml_block(data: dict) -> str:
    body = yaml.safe_dump(data, sort_keys=False).rstrip("\n")
    return "calibration:\n" + "\n".join("  " + line for line in body.splitlines()) + "\n"


def save_calibration(config_path: str | Path, block: dict) -> None:
    """Replace only the ``calibration:`` block in config.yaml."""
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"(?m)^calibration:[ \t]*\n(?:[ \t]+[^\n]*\n|[ \t]*\n)*")
    new_block = _yaml_block(block)
    if pattern.search(text):
        updated = pattern.sub(new_block, text, count=1)
    else:
        updated = text.rstrip("\n") + "\n\n" + new_block
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(updated, encoding="utf-8")
    tmp.replace(path)
