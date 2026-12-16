"""Live browser view: annotated video, decision telemetry, evidence charts and
a four-corner calibration wizard.

Runs uvicorn in a background thread and reads from a :class:`LiveState` that the
session loop fills in. The session stays synchronous; the dashboard only ever reads
a snapshot, so a slow browser tab can never slow down the decision loop.
"""

from __future__ import annotations

import csv
import io
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from starlette.requests import Request

from .calibrate import build_calibration, save_calibration
from .events import read_events
from .metrics import evaluate


class LiveState:
    """Latest annotated frame, status, event feed, timeline samples and report."""

    def __init__(self, history: int = 900) -> None:
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._status: dict = {"state": "starting"}
        self._events: list[dict] = []
        self._history_limit = history
        self._samples: list[dict] = []
        self._safety: list[dict] = []
        self._last_sample_at = -1e9
        self.config_path: str | None = None
        self.log_path: str | None = None
        self.frame_width = 640
        self.frame_height = 480
        self.speed_limit_kmh: float | None = None
        self.evidence_dir: str | None = None
        self._report_key: tuple | None = None
        self._report_cache: dict | None = None

    def publish(self, jpeg: bytes, status: dict, sample: dict | None = None) -> None:
        now = time.monotonic()
        with self._lock:
            self._jpeg = jpeg
            self._status = status
            if sample is not None:
                # Store ~5 Hz, plus every frame on which a request was made so a
                # short-lived decision can never fall between samples.
                if sample.get("request") or now - self._last_sample_at >= 0.2:
                    self._last_sample_at = now
                    self._samples.append({**sample, "t": round(now, 3)})
                    if len(self._samples) > self._history_limit:
                        del self._samples[: len(self._samples) - self._history_limit]

    def note(self, kind: str, text: str) -> None:
        with self._lock:
            self._events.append({"at": time.strftime("%H:%M:%S"), "kind": kind, "text": text})
            self._events = self._events[-40:]

    def record_safety(self, event: dict) -> None:
        """Keep the latest road-safety advisory events for the dashboard."""
        item = dict(event)
        item.setdefault("at", time.strftime("%H:%M:%S"))
        with self._lock:
            self._safety.append(item)
            self._safety = self._safety[-100:]

    def safety_events(self) -> list[dict]:
        with self._lock:
            return list(self._safety)

    def frame(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def history(self) -> list[dict]:
        with self._lock:
            return list(self._samples)

    def report_summary(self) -> dict:
        """Metrics for the log written so far; cached by log file mtime/size."""
        path = self.log_path
        if not path or not Path(path).exists():
            return {"available": False}
        try:
            stat = Path(path).stat()
        except OSError:
            return {"available": False}
        key = (path, stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if self._report_key == key and self._report_cache is not None:
                return dict(self._report_cache)
        try:
            summary = evaluate(read_events(path))
        except Exception as exc:  # log may be mid-write; keep the dashboard alive
            return {"available": False, "error": str(exc)}
        summary["available"] = True
        with self._lock:
            self._report_key = key
            self._report_cache = summary
        return dict(summary)


@dataclass
class DashboardServer:
    host: str = "127.0.0.1"
    port: int = 8000
    state: LiveState = field(default_factory=LiveState)
    _thread: threading.Thread | None = None
    _server: object | None = None

    def start(self) -> None:
        import uvicorn  # imported here so the rest of the package does not need it

        app = build_app(self.state)
        config = uvicorn.Config(app, host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


def build_app(state: LiveState):
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

    app = FastAPI(title="Adaptive crossing", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/status")
    def status() -> JSONResponse:
        return JSONResponse(state.status())

    @app.get("/events")
    def events() -> JSONResponse:
        return JSONResponse(state.events())

    @app.get("/history")
    def history() -> JSONResponse:
        return JSONResponse(state.history())

    @app.get("/safety")
    def safety() -> JSONResponse:
        return JSONResponse(
            {
                "advisory_only": True,
                "speed_limit_kmh": state.speed_limit_kmh,
                "events": state.safety_events(),
            }
        )

    @app.get("/evidence/{name}")
    def evidence(name: str) -> Response:
        directory = state.evidence_dir
        if not directory or not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpg", name):
            return Response(status_code=404)
        root = Path(directory).resolve()
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            return Response(status_code=404)
        return Response(content=path.read_bytes(), media_type="image/jpeg")

    @app.get("/snapshot.jpg")
    def snapshot() -> Response:
        jpeg = state.frame()
        if jpeg is None:
            return Response(status_code=204)
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/stream")
    def stream() -> StreamingResponse:
        def frames():
            while True:
                jpeg = state.frame()
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/report.json")
    def report_json() -> JSONResponse:
        return JSONResponse(state.report_summary())

    @app.get("/report", response_class=HTMLResponse)
    def report_page() -> HTMLResponse:
        summary = state.report_summary()
        if not summary.get("available"):
            return HTMLResponse(
                "<!doctype html><meta charset='utf-8'><title>Report</title>"
                "<body style='font:14px system-ui;padding:24px'><h1>No session log yet</h1>"
                "<p>Start a run with logging enabled, then reload this page.</p>"
                "<p><a href='/'>back to live view</a></p></body>"
            )
        return HTMLResponse(_report_page_html(summary))

    @app.get("/report.csv")
    def report_csv() -> Response:
        summary = state.report_summary()
        outcomes = summary.get("outcomes") or []
        fields = [
            "request_id",
            "cycle",
            "phase",
            "remaining_s",
            "granted_ms",
            "response_s",
            "lead_time_s",
            "necessary",
        ]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for row in outcomes:
            writer.writerow(
                {
                    "request_id": row.get("request_id"),
                    "cycle": row.get("cycle"),
                    "phase": row.get("phase"),
                    "remaining_s": row.get("remaining_s"),
                    "granted_ms": row.get("granted_ms"),
                    "response_s": round(row.get("response_s", 0.0), 4)
                    if row.get("response_s") is not None
                    else None,
                    "lead_time_s": row.get("track_age_s"),
                    "necessary": bool(row.get("still_crossing_at_original_deadline", False)),
                }
            )
        return Response(
            content=buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="outcomes.csv"'},
        )

    @app.get("/history.csv")
    def history_csv() -> Response:
        samples = state.history()
        fields = ["t", "phase", "end_in_s", "required_s", "in_zone", "request", "want_ms", "cycle"]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample)
        return Response(
            content=buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="history.csv"'},
        )

    @app.get("/calibrate", response_class=HTMLResponse)
    def calibrate_page() -> str:
        return CALIBRATE_PAGE

    @app.post("/api/calibration")
    async def api_calibration(request: Request) -> JSONResponse:
        if not state.config_path:
            return JSONResponse({"ok": False, "error": "config path not configured"}, status_code=400)
        try:
            payload = await request.json()
        except Exception as exc:
            return JSONResponse({"ok": False, "error": f"invalid JSON: {exc}"}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"ok": False, "error": "expected a JSON object"}, status_code=400)
        try:
            block = build_calibration(
                payload.get("image_corners") or [],
                payload.get("crossing_width_m"),
                payload.get("crossing_length_m"),
                width_px=state.frame_width,
                height_px=state.frame_height,
            )
            save_calibration(state.config_path, block)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return JSONResponse(
            {
                "ok": True,
                "calibration": block,
                "message": "saved to config.yaml; restart the run to apply",
            }
        )

    return app


def _report_page_html(summary: dict) -> str:
    import html

    def row(label: str, value, unit: str = "") -> str:
        if value is None:
            shown = "n/a"
        elif isinstance(value, float):
            shown = f"{value:.3f}{unit}"
        else:
            shown = f"{value}{unit}"
        return f"<tr><th>{html.escape(label)}</th><td>{html.escape(shown)}</td></tr>"

    rows = "".join(
        [
            row("frames", summary.get("frames")),
            row("frames with people", summary.get("frames_with_people")),
            row("detection coverage", summary.get("detection_coverage")),
            row("observations", summary.get("observations")),
            row("requests", summary.get("requests")),
            row("granted", summary.get("granted")),
            row("rejected", summary.get("rejected")),
            row("extensions", summary.get("extensions_ms"), " ms"),
            row("unnecessary", summary.get("unnecessary")),
            row("unnecessary rate", summary.get("unnecessary_rate")),
            row("mean response", summary.get("mean_response_s"), " s"),
            row("max response", summary.get("max_response_s"), " s"),
            row("mean lead time", summary.get("mean_lead_time_s"), " s"),
            row("mean decision latency", summary.get("mean_decision_latency_s"), " s"),
            row("dry-run requests", summary.get("dry_run_requests")),
        ]
    )
    safety = summary.get("safety") or {}
    safety_rows = "".join(
        row(f"safety {kind}", count)
        for kind, count in sorted((safety.get("counts") or {}).items())
    )
    safety_rows += (
        row("max vehicle speed", safety.get("max_speed_kmh"), " km/h")
        + row("mean vehicle speed", safety.get("mean_speed_kmh"), " km/h")
        + row("p95 vehicle speed", safety.get("p95_speed_kmh"), " km/h")
        + row("vehicles tracked", safety.get("vehicles_tracked"))
        + row("vehicle observations", safety.get("vehicle_observations"))
        + row("speed samples above limit", safety.get("overspeed_sample_share"))
        + row("night frames", safety.get("night_frames"))
    )
    safety_event_rows = "".join(
        "<tr>"
        + "<td>" + html.escape(str(e.get("wall", e.get("at", "")))) + "</td>"
        + "<td>" + html.escape(str(e.get("kind", ""))) + "</td>"
        + "<td>" + html.escape(str(e.get("severity", ""))) + "</td>"
        + "<td>" + html.escape(str(e.get("message", ""))) + "</td>"
        + "<td>"
        + (
            "<a href='/evidence/" + html.escape(str(e.get("evidence_file")), quote=True)
            + "' target='_blank'>frame</a>"
            if e.get("evidence_file")
            else ""
        )
        + "</td></tr>"
        for e in (summary.get("safety_events") or [])[-120:]
    ) or "<tr><td colspan='5'>no safety events</td></tr>"
    outcome_rows = "".join(
        "<tr>"
        + "".join(
            html.escape(str(value))
            for value in (
                o.get("request_id"),
                o.get("cycle"),
                o.get("phase"),
                o.get("remaining_s"),
                o.get("granted_ms"),
                "n/a" if o.get("response_s") is None else f"{o['response_s']:.3f}",
                o.get("track_age_s"),
                "yes" if o.get("still_crossing_at_original_deadline") else "no",
            )
        )
        + "</tr>"
        for o in summary.get("outcomes") or []
    ) + ("" if summary.get("outcomes") else "<tr><td colspan='8'>no granted extensions</td></tr>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Session report</title>
<style>
body {{ font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background:#16161a; color:#e8e8ec;
       max-width: 960px; margin: 24px auto; padding: 0 16px; }}
a {{ color:#6ee7a8; }}
table {{ border-collapse: collapse; margin: 12px 0 24px; width: 100%; }}
th, td {{ border: 1px solid #2a2a33; padding: 5px 8px; text-align: left; }}
th {{ background:#1f1f26; color:#9a9aa8; }}
</style></head><body>
<p><a href="/">&larr; live view</a> &nbsp; <a href="/report.csv">download outcomes CSV</a>
&nbsp; <a href="/history.csv">download timeline CSV</a></p>
<h1>Session metrics</h1>
<table>{rows}</table>
<h1>Road-safety advisory layer</h1>
<p>Camera-based estimates; advisory only, never writes to the signal link.
Evidence frames are local files with SHA-256 in the session log. No identity inference.</p>
<table>{safety_rows}</table>
<h1>Granted extensions</h1>
<table><tr><th>id</th><th>cycle</th><th>phase</th><th>remaining s</th><th>granted ms</th>
<th>response s</th><th>lead s</th><th>still crossing at original deadline</th></tr>{outcome_rows}</table>
<h1>Safety events</h1>
<table><tr><th>time</th><th>kind</th><th>severity</th><th>message</th><th>evidence</th></tr>{safety_event_rows}</table>
<p>Definitions in <code>docs/metrics.md</code>. Counterfactual policy sweep:
run <code>python eval/report.py runs/&lt;log&gt;.jsonl</code>.</p>
</body></html>"""


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Adaptive crossing</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 14px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #16161a; color: #e8e8ec; }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 16px; padding: 16px; }
  img { width: 100%; border-radius: 8px; background: #000; display: block; }
  aside { display: flex; flex-direction: column; gap: 12px; }
  .card { background: #1f1f26; border-radius: 8px; padding: 12px; }
  .row { display: flex; justify-content: space-between; gap: 8px; padding: 3px 0; }
  .k { color: #9a9aa8; }
  .v { font-weight: 600; }
  .big { font-size: 26px; font-weight: 700; letter-spacing: .5px; }
  .log { max-height: 260px; overflow-y: auto; font-size: 12px; }
  .log div { padding: 2px 0; border-bottom: 1px solid #2a2a33; }
  .ext { color: #ffc857; }
  .rej { color: #ff8a8a; }
  .ok  { color: #6ee7a8; }
  .critical { color: #ff6b6b; font-weight: 600; }
  .safety { color: #7dd3fc; }
  .vlm { color: #c4b5fd; }
  .chartcard { margin-top: 16px; background:#1f1f26; border-radius:8px; padding:12px; }
  .chartcard canvas { width: 100%; height: 190px; display:block; }
  .legend { display:flex; gap:16px; flex-wrap:wrap; font-size:12px; color:#9a9aa8; margin-bottom:6px; }
  .sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; vertical-align:middle; }
  a { color:#6ee7a8; }
  nav { display:flex; gap:14px; padding: 10px 16px 0; font-size:13px; }
</style>
</head>
<body>
<nav><a href="/">live</a><a href="/calibrate">calibrate</a><a href="/report">session report</a>
<a href="/history.csv">timeline csv</a></nav>
<main>
  <section>
    <img id="vid" src="/stream" alt="annotated crosswalk">
    <div class="chartcard">
      <div class="legend">
        <span><span class="sw" style="background:#ffc857"></span>phase time left (s)</span>
        <span><span class="sw" style="background:#ff6b6b"></span>slowest pedestrian required (s)</span>
        <span><span class="sw" style="background:#6ee7a8"></span>extension request</span>
        <span>last 60 s</span>
      </div>
      <canvas id="chart" width="900" height="190"></canvas>
    </div>
  </section>
  <aside>
    <div class="card">
      <div class="big" id="phase">--</div>
      <div class="row"><span class="k">time left</span><span class="v" id="left">--</span></div>
      <div class="row"><span class="k">cycle</span><span class="v" id="cycle">--</span></div>
      <div class="row"><span class="k">added</span><span class="v" id="added">--</span></div>
      <div class="row"><span class="k">link</span><span class="v" id="link">--</span></div>
    </div>
    <div class="card">
      <div class="row"><span class="k">mode</span><span class="v" id="mode">--</span></div>
      <div class="row"><span class="k">frames</span><span class="v" id="frames">--</span></div>
      <div class="row"><span class="k">in crossing</span><span class="v" id="inside">--</span></div>
      <div class="row"><span class="k">requests</span><span class="v" id="requests">--</span></div>
      <div class="row"><span class="k">granted</span><span class="v" id="granted">--</span></div>
      <div class="row"><span class="k">decision lat.</span><span class="v" id="lat">--</span></div>
    </div>
    <div class="card">
      <div class="k" style="margin-bottom:6px">evidence (this session)</div>
      <div class="row"><span class="k">coverage</span><span class="v" id="ev-cov">--</span></div>
      <div class="row"><span class="k">mean response</span><span class="v" id="ev-resp">--</span></div>
      <div class="row"><span class="k">unnecessary rate</span><span class="v" id="ev-rate">--</span></div>
      <div class="row"><span class="k">unnecessary / granted</span><span class="v" id="ev-un">--</span></div>
    </div>
    <div class="card">
      <div class="k" style="margin-bottom:6px">road safety (advisory only)</div>
      <div class="row"><span class="k">night mode</span><span class="v" id="sf-night">--</span></div>
      <div class="row"><span class="k">vehicles</span><span class="v" id="sf-veh">--</span></div>
      <div class="row"><span class="k">max speed</span><span class="v" id="sf-speed">--</span></div>
      <div class="row"><span class="k">emergency</span><span class="v" id="sf-emg">--</span></div>
      <div class="row"><span class="k">alerts</span><span class="v" id="sf-alerts">--</span></div>
    </div>
    <div class="card">
      <div class="k" style="margin-bottom:6px">events</div>
      <div class="log" id="log"></div>
    </div>
  </aside>
</main>
<script>
const el = (id) => document.getElementById(id);
// Event text can include VLM output; never inject it as HTML.
const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
}[c]));
const PHASE_COLOURS = {
  VEH_GREEN: 'rgba(80,220,120,0.08)', VEH_YELLOW: 'rgba(255,200,87,0.12)',
  ALL_RED: 'rgba(255,107,107,0.12)', PED_GREEN: 'rgba(110,231,168,0.12)',
  PED_CLEARANCE: 'rgba(255,200,87,0.12)'
};

function drawChart(samples) {
  const c = el('chart'), ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!samples || !samples.length) {
    ctx.fillStyle = '#9a9aa8'; ctx.font = '13px monospace';
    ctx.fillText('waiting for samples...', 14, 28);
    return;
  }
  const latest = samples[samples.length - 1].t;
  const t0 = Math.max(samples[0].t, latest - 60);
  const span = Math.max(latest - t0, 1);
  let ymax = 6;
  for (const s of samples) {
    if (s.end_in_s != null) ymax = Math.max(ymax, s.end_in_s);
    if (s.required_s != null) ymax = Math.max(ymax, s.required_s);
  }
  ymax = Math.ceil(ymax / 2) * 2 + 1;
  const x = (t) => 48 + (t - t0) / span * (W - 60);
  const y = (v) => H - 22 - v / ymax * (H - 38);

  // phase bands
  let prev = null;
  for (const s of samples) {
    if (s.t < t0) continue;
    if (prev && s.phase && prev.phase && s.phase !== prev.phase) {
      ctx.fillStyle = PHASE_COLOURS[prev.phase] || 'rgba(255,255,255,0.03)';
      ctx.fillRect(x(prev.t), 8, Math.max(x(s.t) - x(prev.t), 1), H - 30);
    }
    prev = s;
  }
  // grid + axes
  ctx.strokeStyle = '#2a2a33'; ctx.lineWidth = 1;
  ctx.fillStyle = '#9a9aa8'; ctx.font = '11px monospace';
  for (let v = 0; v <= ymax; v += Math.max(2, Math.round(ymax / 5))) {
    ctx.beginPath(); ctx.moveTo(48, y(v)); ctx.lineTo(W - 12, y(v)); ctx.stroke();
    ctx.fillText(v + 's', 8, y(v) + 4);
  }
  const line = (key, colour) => {
    ctx.strokeStyle = colour; ctx.lineWidth = 2; ctx.beginPath();
    let started = false;
    for (const s of samples) {
      if (s.t < t0 || s[key] == null) { started = false; continue; }
      const px = x(s.t), py = y(s[key]);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.stroke();
  };
  line('required_s', '#ff6b6b');
  line('end_in_s', '#ffc857');
  for (const s of samples) {
    if (s.request && s.t >= t0) {
      const px = x(s.t);
      ctx.strokeStyle = '#6ee7a8'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(px, 8); ctx.lineTo(px, H - 22); ctx.stroke();
      ctx.fillStyle = '#6ee7a8';
      ctx.fillText('+' + Math.round((s.want_ms || 0) / 100) / 10 + 's', Math.min(px + 3, W - 46), 18);
    }
  }
}

async function tick() {
  try {
    const s = await (await fetch('/status')).json();
    el('phase').textContent = s.phase ?? '--';
    el('left').textContent = s.end_in_s != null ? s.end_in_s.toFixed(1) + ' s' : '--';
    el('cycle').textContent = s.cycle ?? '--';
    el('added').textContent = s.ext_ms ? '+' + (s.ext_ms / 1000).toFixed(0) + ' s' : '0 s';
    el('link').textContent = s.pc_link ? 'ok' : 'lost';
    el('link').style.color = s.pc_link ? '#6ee7a8' : '#ff8a8a';
    el('mode').textContent = s.dry_run ? 'dry run' : 'closed loop';
    el('frames').textContent = s.frames ?? 0;
    el('inside').textContent = s.in_zone ?? 0;
    el('requests').textContent = s.requests ?? 0;
    el('granted').textContent = s.granted ?? 0;
    el('lat').textContent = s.decision_latency_s != null
      ? (s.decision_latency_s * 1000).toFixed(0) + ' ms' : '--';
    const log = await (await fetch('/events')).json();
    el('log').innerHTML = log.slice().reverse().map(e =>
      `<div class="${escapeHtml(e.kind)}">${escapeHtml(e.at)} ${escapeHtml(e.text)}</div>`).join('');
    const hist = await (await fetch('/history')).json();
    drawChart(hist);
    const r = await (await fetch('/report.json')).json();
    if (r.available) {
      el('ev-cov').textContent = r.detection_coverage != null
        ? (r.detection_coverage * 100).toFixed(0) + '%' : '--';
      el('ev-resp').textContent = r.mean_response_s != null
        ? (r.mean_response_s * 1000).toFixed(0) + ' ms' : '--';
      el('ev-rate').textContent = r.unnecessary_rate != null
        ? (r.unnecessary_rate * 100).toFixed(0) + '%' : '--';
      el('ev-un').textContent = (r.unnecessary ?? 0) + ' / ' + (r.granted ?? 0);
    }
    el('sf-night').textContent = s.night ? 'ON' : 'day';
    el('sf-night').style.color = s.night ? '#ffc857' : '#e8e8ec';
    el('sf-veh').textContent = s.vehicles ?? 0;
    el('sf-speed').textContent = s.max_speed_kmh != null
      ? s.max_speed_kmh.toFixed(0) + ' km/h' : '--';
    el('sf-emg').textContent = s.emergency ? 'POSSIBLE' : 'none';
    el('sf-emg').style.color = s.emergency ? '#ff6b6b' : '#e8e8ec';
    const sc = s.safety_counts || {};
    const parts = Object.entries(sc).map(([k, v]) => k + ':' + v);
    el('sf-alerts').textContent = parts.length ? parts.join(' ') : 'none';
  } catch (err) { /* transient fetch failure while the loop is busy */ }
}
setInterval(tick, 500);
tick();
</script>
</body>
</html>
"""


CALIBRATE_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Calibrate crosswalk</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #16161a; color: #e8e8ec; padding: 16px; }
  a { color:#6ee7a8; }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 16px; }
  canvas { width: 100%; background:#000; border-radius:8px; cursor: crosshair; display:block; }
  .card { background:#1f1f26; border-radius:8px; padding:12px; margin-bottom:12px; }
  label { display:block; margin:8px 0 3px; color:#9a9aa8; font-size:12px; }
  input { width:100%; box-sizing:border-box; background:#16161a; color:#e8e8ec;
          border:1px solid #35353f; border-radius:5px; padding:6px 8px; font:inherit; }
  button { background:#2e7d5b; color:white; border:0; border-radius:6px; padding:8px 12px;
           font:inherit; cursor:pointer; margin-top:10px; }
  button.alt { background:#35353f; }
  #msg { color:#ffc857; min-height:42px; font-size:12px; margin-top:10px; }
  .ok { color:#6ee7a8 !important; }
  .err { color:#ff8a8a !important; }
</style>
</head>
<body>
<nav><a href="/">&larr; live view</a></nav>
<h1>Crosswalk calibration</h1>
<p style="color:#9a9aa8;max-width:760px">
Click the four painted-crosswalk corners <b>in order: near-left, near-right,
far-right, far-left</b> (as seen from the camera). Near means the curb closest to
the camera. Then enter the tape-measured width across and length curb-to-curb.
The four image points plus these two measurements define the ground homography
exactly (reprojection error is 0 px at the four corners; the grid preview is the
visual check that corner order and perspective look right). Saving rewrites only the
<code>calibration:</code> block of config.yaml; restart the run to apply it.
</p>
<main>
  <section><canvas id="cv" width="640" height="480"></canvas></section>
  <aside>
    <div class="card">
      <div id="count">0 / 4 corners clicked</div>
      <div id="pts" style="font-size:12px;color:#9a9aa8;margin-top:6px"></div>
      <label for="w">width across crossing (m)</label>
      <input id="w" type="number" min="0.1" step="0.05" value="6.0">
      <label for="l">length curb to curb (m)</label>
      <input id="l" type="number" min="0.1" step="0.05" value="4.0">
      <button id="save">Validate &amp; save to config.yaml</button>
      <button id="reset" class="alt">Reset corners</button>
      <button id="refresh" class="alt">Reload current frame</button>
      <div id="msg"></div>
    </div>
    <div class="card" style="font-size:12px;color:#9a9aa8">
      <b>Order reminder</b><br>
      1 near-left &nbsp; 2 near-right<br>
      3 far-right &nbsp; 4 far-left<br><br>
      A grid preview appears inside the quadrilateral once four corners are set.
      If the camera image is mirrored/upside-down, fix that before calibrating.
    </div>
  </aside>
</main>
<script>
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let img = new Image(), corners = [], pw = 0, pl = 0;
const labels = ['near-left', 'near-right', 'far-right', 'far-left'];

function loadFrame() {
  const next = new Image();
  next.onload = () => { img = next; cv.width = img.naturalWidth; cv.height = img.naturalHeight; draw(); };
  next.src = '/snapshot.jpg?ts=' + Date.now();
}

// Simple projective grid preview: bilinear interpolation between the clicked
// corners is close enough to show the zone orientation; the saved homography is exact.
function bilerp(u, v) {
  const [a, b, c, d] = corners; // near-left, near-right, far-right, far-left
  const top = [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
  const bot = [d[0] + (c[0] - d[0]) * u, d[1] + (c[1] - d[1]) * u];
  return [top[0] + (bot[0] - top[0]) * v, top[1] + (bot[1] - top[1]) * v];
}

function draw() {
  if (img.complete && img.naturalWidth) ctx.drawImage(img, 0, 0);
  if (corners.length > 1) {
    ctx.strokeStyle = '#ffc857'; ctx.lineWidth = 2; ctx.beginPath();
    corners.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    if (corners.length === 4) ctx.closePath();
    ctx.stroke();
  }
  if (corners.length === 4) {
    ctx.strokeStyle = 'rgba(110,231,168,0.55)'; ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const u = i / 4;
      ctx.beginPath();
      for (let v = 0; v <= 1.0001; v += 0.05) {
        const [x, y] = bilerp(u, v);
        v ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke();
      ctx.beginPath();
      for (let j = 0; j <= 1.0001; j += 0.05) {
        const [x, y] = bilerp(j, u);
        j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
  }
  corners.forEach((p, i) => {
    ctx.fillStyle = '#6ee7a8'; ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, 7); ctx.fill();
    ctx.fillStyle = '#16161a'; ctx.font = 'bold 11px monospace';
    ctx.fillText(String(i + 1), p[0] - 3, p[1] + 4);
    ctx.fillStyle = '#e8e8ec'; ctx.font = '12px monospace';
    ctx.fillText(labels[i] + ' (' + Math.round(p[0]) + ',' + Math.round(p[1]) + ')', p[0] + 9, p[1] - 7);
  });
  document.getElementById('count').textContent = corners.length + ' / 4 corners clicked';
  document.getElementById('pts').innerHTML = corners.map((p, i) =>
    labels[i] + ': [' + p[0].toFixed(1) + ', ' + p[1].toFixed(1) + ']'
  ).join('<br>') || 'no points yet';
}

cv.addEventListener('click', (e) => {
  const r = cv.getBoundingClientRect();
  const x = (e.clientX - r.left) * cv.width / r.width;
  const y = (e.clientY - r.top) * cv.height / r.height;
  if (corners.length >= 4) corners = [];
  corners.push([Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
  draw();
});

document.getElementById('reset').onclick = () => {
  corners = []; document.getElementById('msg').textContent = ''; draw();
};
document.getElementById('refresh').onclick = loadFrame;
document.getElementById('save').onclick = async () => {
  const msg = document.getElementById('msg');
  msg.className = ''; msg.textContent = 'saving...';
  if (corners.length !== 4) { msg.className = 'err'; msg.textContent = 'click all four corners first'; return; }
  try {
    const res = await fetch('/api/calibration', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image_corners: corners,
        crossing_width_m: parseFloat(document.getElementById('w').value),
        crossing_length_m: parseFloat(document.getElementById('l').value),
      }),
    });
    const body = await res.json();
    if (body.ok) {
      msg.className = 'ok';
      msg.innerHTML = 'Saved. Restart the run to apply.<br>' +
        'polygon: ' + JSON.stringify(body.calibration.crosswalk_polygon) +
        '<br>length: ' + body.calibration.crossing_length_m + ' m, width: ' +
        body.calibration.crossing_width_m + ' m';
    } else {
      msg.className = 'err'; msg.textContent = 'rejected: ' + body.error;
    }
  } catch (err) {
    msg.className = 'err'; msg.textContent = 'network error: ' + err;
  }
};
loadFrame();
</script>
</body>
</html>
"""
