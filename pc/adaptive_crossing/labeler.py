"""Frame labeler: annotate a clip, write YOLO-format labels.

Two jobs with one dataset:

* precision/recall for the detection-quality claim in the report, and
* the training set for the assistive-device classes YOLOv8 does not know
  (cane, crutch, wheelchair, walker), which the roadmap needs.

Labels go out as standard YOLO `.txt` (``class cx cy w h``, normalised 0..1) next to
a ``classes.txt``, so the output drops straight into ``yolo train`` with no converter.

    python -m adaptive_crossing label --video path/to/clip.mp4 --stride 15
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: Class ids written into the label files. Order matters: it is the training contract.
CLASSES = ["person", "cane", "crutch", "wheelchair", "walker"]


# --------------------------------------------------------------------------- #
# Frame extraction and label I/O
# --------------------------------------------------------------------------- #


def extract_frames(
    video: str | Path, out_dir: str | Path, stride: int = 15, max_frames: int = 400
) -> list[dict]:
    """Dump every ``stride``-th frame as a JPEG plus a manifest of what was written."""
    import cv2  # deferred: label maths is testable without opencv

    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video {video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    entries: list[dict] = []
    index = 0
    kept = 0
    while kept < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride == 0:
            name = f"{kept:05d}.jpg"
            cv2.imwrite(str(frames_dir / name), frame)
            entries.append(
                {
                    "index": kept,
                    "file": name,
                    "source_frame": index,
                    "t_s": round(index / fps, 3),
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                }
            )
            kept += 1
        index += 1
    capture.release()

    (out_dir / "manifest.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")
    (out_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    return entries


def to_yolo(boxes: list[dict], width: int, height: int) -> str:
    """``[{cls,x1,y1,x2,y2}]`` in pixels -> YOLO text lines."""
    lines = []
    for box in boxes:
        x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        w = abs(x2 - x1) / width
        h = abs(y2 - y1) / height
        lines.append(f"{int(box.get('cls', 0))} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def from_yolo(text: str, width: int, height: int) -> list[dict]:
    """YOLO text lines -> pixel boxes, for redisplay in the browser."""
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, cx, cy, w, h = (float(p) for p in parts[:5])
        boxes.append(
            {
                "cls": int(cls),
                "x1": (cx - w / 2) * width,
                "y1": (cy - h / 2) * height,
                "x2": (cx + w / 2) * width,
                "y2": (cy + h / 2) * height,
            }
        )
    return boxes


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #


@dataclass
class Labeler:
    root: Path
    entries: list[dict]

    @property
    def labels_dir(self) -> Path:
        directory = self.root / "labels"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def label_path(self, index: int) -> Path:
        return self.labels_dir / f"{index:05d}.txt"

    def progress(self) -> dict:
        done = sum(1 for e in self.entries if self.label_path(e["index"]).exists())
        return {"labelled": done, "total": len(self.entries)}


def build_app(labeler: Labeler):
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="Crosswalk labeler", docs_url=None, redoc_url=None)
    app.mount("/frames", StaticFiles(directory=str(labeler.root / "frames")), name="frames")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.replace("__CLASSES__", json.dumps(CLASSES))

    @app.get("/manifest")
    def manifest() -> JSONResponse:
        return JSONResponse({"entries": labeler.entries, "progress": labeler.progress()})

    @app.get("/label/{index}")
    def get_label(index: int) -> JSONResponse:
        entry = labeler.entries[index]
        path = labeler.label_path(index)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        return JSONResponse(
            {
                "boxes": from_yolo(text, entry["width"], entry["height"]),
                "exists": path.exists(),
            }
        )

    @app.post("/label/{index}")
    async def put_label(index: int, request: Request) -> JSONResponse:
        entry = labeler.entries[index]
        body = await request.json()
        text = to_yolo(body.get("boxes", []), entry["width"], entry["height"])
        labeler.label_path(index).write_text(text, encoding="utf-8")
        return JSONResponse({"saved": True, "progress": labeler.progress()})

    return app


def run(video: str, out: str, stride: int = 15, port: int = 8100, max_frames: int = 400) -> None:
    import uvicorn

    root = Path(out)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"reusing {len(entries)} frames from {root}")
    else:
        entries = extract_frames(video, root, stride, max_frames)
        print(f"extracted {len(entries)} frames into {root}")

    labeler = Labeler(root=root, entries=entries)
    print(f"labeler: http://127.0.0.1:{port}   (labels -> {labeler.labels_dir})")
    uvicorn.run(build_app(labeler), host="127.0.0.1", port=port, log_level="warning")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Crosswalk labeler</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #16161a; color: #e8e8ec;
         font: 13px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; }
  header { display: flex; gap: 16px; align-items: center; padding: 10px 14px;
           background: #1f1f26; }
  main { padding: 14px; }
  #wrap { position: relative; display: inline-block; cursor: crosshair; }
  #wrap img { display: block; max-width: 100%; }
  #wrap canvas { position: absolute; inset: 0; }
  .pill { background: #2b2b38; padding: 3px 8px; border-radius: 999px; }
  select, button { background: #2b2b38; color: #e8e8ec; border: 1px solid #3a3a48;
                   border-radius: 6px; padding: 4px 8px; font: inherit; }
  button:hover { border-color: #6ee7a8; }
  .muted { color: #9a9aa8; }
  #hint { margin-top: 8px; }
</style>
</head>
<body>
<header>
  <strong>labeler</strong>
  <span class="pill" id="pos">0 / 0</span>
  <span class="pill" id="prog">0 labelled</span>
  <label class="muted">class <select id="cls"></select></label>
  <button id="prev">&larr; prev</button>
  <button id="next">next &rarr;</button>
  <button id="save">save (S)</button>
  <button id="clear">clear</button>
  <span class="muted" id="msg"></span>
</header>
<main>
  <div id="wrap">
    <img id="img" alt="frame">
    <canvas id="cv"></canvas>
  </div>
  <div id="hint" class="muted">
    drag to draw a box · right-click a box to delete it · S saves · arrows navigate
  </div>
</main>
<script>
const CLASSES = __CLASSES__;
let entries = [], pos = 0, boxes = [], drawing = null, dirty = false;
const img = document.getElementById('img'), cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

CLASSES.forEach((name, i) => {
  const o = document.createElement('option');
  o.value = i; o.textContent = name;
  document.getElementById('cls').appendChild(o);
});

const COLOURS = ['#6ee7a8', '#ffc857', '#ff8a8a', '#8ab4ff', '#d48aff'];

function redraw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  boxes.forEach((b, i) => {
    const scale = cv.width / img.naturalWidth;
    const x = b.x1 * scale, y = b.y1 * scale,
          w = (b.x2 - b.x1) * scale, h = (b.y2 - b.y1) * scale;
    ctx.strokeStyle = COLOURS[b.cls % COLOURS.length];
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = COLOURS[b.cls % COLOURS.length];
    ctx.font = '12px monospace';
    ctx.fillText(CLASSES[b.cls] + ' #' + i, x + 3, Math.max(y - 5, 12));
  });
  if (drawing) {
    const d = drawing;
    ctx.strokeStyle = '#ffffff'; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
    ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1),
                   Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
    ctx.setLineDash([]);
  }
}

function fit() {
  cv.width = img.clientWidth; cv.height = img.clientHeight;
  redraw();
}

async function load(i) {
  if (dirty) await save();
  pos = Math.max(0, Math.min(i, entries.length - 1));
  const e = entries[pos];
  img.src = '/frames/' + e.file;
  const data = await (await fetch('/label/' + pos)).json();
  boxes = data.boxes || [];
  dirty = false;
  document.getElementById('pos').textContent =
    (pos + 1) + ' / ' + entries.length + '  t=' + e.t_s.toFixed(2) + 's';
  img.onload = fit;
}

async function save() {
  const res = await (await fetch('/label/' + pos, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({boxes})
  })).json();
  dirty = false;
  document.getElementById('prog').textContent = res.progress.labelled + ' labelled';
  document.getElementById('msg').textContent = 'saved ' + boxes.length + ' box(es)';
}

function point(ev) {
  const r = cv.getBoundingClientRect();
  const scale = img.naturalWidth / cv.width;
  return {x: (ev.clientX - r.left) * scale, y: (ev.clientY - r.top) * scale};
}

cv.addEventListener('mousedown', (ev) => {
  if (ev.button === 2) return;
  const p = point(ev);
  drawing = {x0: p.x, y0: p.y, x1: p.x, y1: p.y};
});
cv.addEventListener('mousemove', (ev) => {
  if (!drawing) return;
  const p = point(ev); drawing.x1 = p.x; drawing.y1 = p.y; redraw();
});
cv.addEventListener('mouseup', () => {
  if (!drawing) return;
  const d = drawing; drawing = null;
  const box = {
    cls: parseInt(document.getElementById('cls').value, 10) || 0,
    x1: Math.min(d.x0, d.x1), y1: Math.min(d.y0, d.y1),
    x2: Math.max(d.x0, d.x1), y2: Math.max(d.y0, d.y1)
  };
  if (Math.abs(box.x2 - box.x1) > 3 && Math.abs(box.y2 - box.y1) > 3) {
    boxes.push(box); dirty = true;
  }
  redraw();
});
cv.addEventListener('contextmenu', (ev) => {
  ev.preventDefault();
  const p = point(ev);
  const hit = boxes.findIndex(b => p.x >= b.x1 && p.x <= b.x2 && p.y >= b.y1 && p.y <= b.y2);
  if (hit >= 0) { boxes.splice(hit, 1); dirty = true; redraw(); }
});

document.getElementById('prev').onclick = () => load(pos - 1);
document.getElementById('next').onclick = () => load(pos + 1);
document.getElementById('save').onclick = save;
document.getElementById('clear').onclick = () => { boxes = []; dirty = true; redraw(); };

document.addEventListener('keydown', (ev) => {
  if (ev.key === 'ArrowRight') { ev.preventDefault(); load(pos + 1); }
  if (ev.key === 'ArrowLeft') { ev.preventDefault(); load(pos - 1); }
  if (ev.key === 's' || ev.key === 'S') { ev.preventDefault(); save(); }
});

(async () => {
  const data = await (await fetch('/manifest')).json();
  entries = data.entries;
  document.getElementById('prog').textContent = data.progress.labelled + ' labelled';
  if (entries.length) load(0);
})();
</script>
</body>
</html>
"""
