"""HTTP link and ESP32 stream failure handling.

A WiFi dropout must behave like any other transport failure (LinkError) and end
the MJPEG stream gracefully — never kill the session with a raw socket timeout.
"""

from __future__ import annotations

import pytest

from adaptive_crossing import capture
from adaptive_crossing.link import HttpLink, LinkError
from adaptive_crossing.protocol import Extend


def _raise_timeout(*args, **kwargs):
    raise TimeoutError("timed out")


def test_http_get_timeout_becomes_link_error(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _raise_timeout)
    link = HttpLink("http://192.0.2.1:81", timeout_s=0.1)
    with pytest.raises(LinkError):
        link.open()
    with pytest.raises(LinkError):
        link.poll()


def test_http_post_timeout_becomes_link_error(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _raise_timeout)
    link = HttpLink("http://192.0.2.1:81", timeout_s=0.1)
    with pytest.raises(LinkError):
        link.send(Extend(id="1:0", cycle=1, want_ms=7000))


class _DroppingResponse:
    def read(self, size: int) -> bytes:
        raise TimeoutError("stream stalled")

    def close(self) -> None:
        pass


def test_esp32_stream_drop_returns_none(monkeypatch):
    monkeypatch.setattr(capture.urllib.request, "urlopen", lambda *a, **k: _DroppingResponse())
    source = capture.Esp32StreamSource("http://192.0.2.1/stream", timeout_s=0.1)
    assert source.read() is None
    source.close()


def test_http_poll_malformed_state_reply_becomes_link_error():
    link = HttpLink("http://192.0.2.1:81", timeout_s=0.1)
    link._get = lambda path: '{"t":"state","seq":1}\n'  # type: ignore[assignment]
    with pytest.raises(LinkError):
        link.poll()


def test_http_send_malformed_extend_reply_becomes_link_error():
    link = HttpLink("http://192.0.2.1:81", timeout_s=0.1)
    link._post = lambda path, body: '{"t":"ack","id":"1:0"}\n'  # type: ignore[assignment]
    with pytest.raises(LinkError):
        link.send(Extend(id="1:0", cycle=1, want_ms=1000))
