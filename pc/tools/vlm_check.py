"""Run the optional local VLM backend on an image (or a synthetic scene).

    python tools/vlm_check.py
    python tools/vlm_check.py --image frame.jpg --json

Advisory smoke check only: downloads the configured small model on first run
(cached by Hugging Face afterwards) and prints one scene note plus latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_crossing.config import load
from adaptive_crossing.vlm import TransformersVlmBackend


def synthetic_scene(width: int = 640, height: int = 480):
    import numpy as np

    image = np.full((height, width, 3), 118, dtype=np.uint8)
    cv2.rectangle(image, (0, height // 2), (width, height), (88, 90, 94), -1)
    for i in range(6):
        x = int(width * 0.28) + i * 34
        cv2.line(image, (x, height // 2 + 20), (x - 18, height - 10), (235, 235, 235), 8)
    # Simple stylized person waiting at the near kerb.
    px, py = int(width * 0.18), height // 2 - 10
    cv2.circle(image, (px, py - 44), 9, (180, 160, 130), -1)
    cv2.rectangle(image, (px - 9, py - 36), (px + 9, py + 10), (190, 90, 60), -1)
    cv2.line(image, (px - 6, py + 10), (px - 8, py + 42), (40, 45, 70), 6)
    cv2.line(image, (px + 6, py + 10), (px + 9, py + 42), (40, 45, 70), 6)
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=None, help="BGR image file; default synthetic scene")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    cfg = load()
    vlm_cfg = cfg.vlm
    if args.model:
        from dataclasses import replace

        vlm_cfg = replace(vlm_cfg, model=args.model)
    if args.device:
        from dataclasses import replace

        vlm_cfg = replace(vlm_cfg, device=args.device)
    if args.max_new_tokens:
        from dataclasses import replace

        vlm_cfg = replace(vlm_cfg, max_new_tokens=args.max_new_tokens)

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise SystemExit(f"cannot read image: {args.image}")
    else:
        image = synthetic_scene()

    backend = TransformersVlmBackend(vlm_cfg)
    started = time.perf_counter()
    text = backend(image)
    elapsed = time.perf_counter() - started
    payload = {
        "model": vlm_cfg.model,
        "device": backend.device,
        "load_s": backend.load_s,
        "first_call_s": round(elapsed, 3),
        "infer_s": backend.last_infer_s,
        "text": text,
        "advisory_only": True,
        "review_required": True,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"model: {payload['model']}  device: {payload['device']}")
        print(f"load: {payload['load_s']}s  first call: {payload['first_call_s']}s")
        print(f"note: {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
