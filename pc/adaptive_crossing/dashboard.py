"""Live browser view: annotated video plus the current decision state.

Runs uvicorn in a background thread and reads from a :class:`LiveState` that the
session loop fills in. The session stays synchronous; the dashboard only ever reads
a snapshot, so a slow browser tab can never slow down the decision loop.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


class LiveState:
    """Latest annotated frame and status, safe to read from another thread."""

    def __init__(self, history: int = 40) -> None:
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._status: dict = {"state": "starting"}
        self._events: list[dict] = []
        self._history = history

    def publish(self, jpeg: bytes, status: dict) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._status = status

    def note(self, kind: str, text: str) -> None:
        with self._lock:
            self._events.append({"at": time.strftime("%H:%M:%S"), "kind": kind, "text": text})
            self._events = self._events[-self._history :]

    def frame(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)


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
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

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

    return app


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Adaptive crossing</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 14px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #16161a; color: #e8e8ec; }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 16px; padding: 16px; }
  img { width: 100%; border-radius: 8px; background: #000; display: block; }
  aside { display: flex; flex-direction: column; gap: 12px; }
  .card { background: #1f1f26; border-radius: 8px; padding: 12px; }
  .row { display: flex; justify-content: space-between; gap: 8px; padding: 3px 0; }
  .k { color: #9a9aa8; }
  .v { font-weight: 600; }
  .big { font-size: 26px; font-weight: 700; letter-spacing: .5px; }
  .log { max-height: 320px; overflow-y: auto; font-size: 12px; }
  .log div { padding: 2px 0; border-bottom: 1px solid #2a2a33; }
  .ext { color: #ffc857; }
  .rej { color: #ff8a8a; }
  .ok  { color: #6ee7a8; }
</style>
</head>
<body>
<main>
  <section><img id="vid" src="/stream" alt="annotated crosswalk"></section>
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
      <div class="k" style="margin-bottom:6px">events</div>
      <div class="log" id="log"></div>
    </div>
  </aside>
</main>
<script>
const el = (id) => document.getElementById(id);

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
      `<div class="${e.kind}">${e.at} ${e.text}</div>`).join('');
  } catch (err) { /* transient fetch failure while the loop is busy */ }
}
setInterval(tick, 500);
tick();
</script>
</body>
</html>
"""
