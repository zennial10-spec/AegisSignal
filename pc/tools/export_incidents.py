"""Export a human-review incident bundle from a session JSONL log.

    python tools/export_incidents.py runs/session-....jsonl --out incident-review.zip

Includes only safety events that have an evidence JPEG, verifies each SHA-256
against the event log, and writes a ZIP with ``manifest.json`` + ``evidence/``.
Nothing is uploaded or reported automatically: the operator reviews the bundle
before deciding whether to share it with an authority.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_crossing.events import read_events

NOTICE = (
    "Camera-based prototype advisory evidence, not a calibrated enforcement "
    "measurement. Contains no identity inference. Human review is required "
    "before any enforcement, emergency or disciplinary action."
)


def export_incidents(
    log_path: str | Path,
    out_path: str | Path,
    evidence_dir: str | Path = "runs/evidence",
    kind: str | None = None,
) -> dict:
    events = read_events(log_path)
    selected = [
        e
        for e in events
        if e.get("t") == "safety"
        and e.get("evidence_file")
        and (kind is None or e.get("kind") == kind)
    ]
    root = Path(evidence_dir).resolve()
    incidents: list[dict] = []
    blobs: list[tuple[str, bytes]] = []
    for event in selected:
        name = str(event["evidence_file"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpg", name):
            raise ValueError(f"unsafe evidence filename in log: {name}")
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise FileNotFoundError(f"evidence frame missing: {path}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        expected = event.get("evidence_sha256")
        if not expected or len(expected) != 64:
            raise ValueError(f"evidence missing or invalid SHA-256 in log: {name}")
        if expected != digest:
            raise ValueError(f"evidence hash mismatch: {name}")
        stored_name = f"evidence/{name}"
        blobs.append((stored_name, data))
        incidents.append(
            {
                "event": event,
                "file": stored_name,
                "sha256": digest,
                "hash_verified": True,
                "review_required": True,
            }
        )

    manifest = {
        "schema": "adaptive-crossing-incidents-v1",
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "source_log": Path(log_path).name,
        "advisory_only": True,
        "review_required": True,
        "notice": NOTICE,
        "count": len(incidents),
        "incidents": incidents,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        for name, data in blobs:
            bundle.writestr(name, data)
    return {"out": str(out), "count": len(incidents)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", help="session JSONL log")
    parser.add_argument("--evidence-dir", default="runs/evidence")
    parser.add_argument("--out", default="incident-review.zip")
    parser.add_argument("--kind", default=None, help="only this safety event kind")
    args = parser.parse_args()
    try:
        result = export_incidents(args.log, args.out, args.evidence_dir, args.kind)
    except (OSError, ValueError) as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 2
    print(f"exported {result['count']} reviewable incident(s) to {result['out']}")
    print("human review required; nothing was sent to any authority")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
