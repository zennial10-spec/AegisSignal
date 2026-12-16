"""Frame sources: laptop webcam, video file, and the ESP32-CAM MJPEG stream.

Every source returns the same :class:`Frame`, so the rest of the pipeline does not
care where pixels came from. That is what lets the project be developed against a
webcam and demonstrated on the camera module without changing the policy.

A note on time: the ESP32-CAM does not expose its own capture timestamp over MJPEG,
so ``captured_at`` is when the PC received the frame. Every latency we report is
therefore an upper bound on the true optical latency, which is the honest direction
to be wrong in.
"""

from __future__ import annotations

import http.client
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

try:  # capture is only exercised when a camera exists; keep imports soft.
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from .config import CameraConfig


@dataclass(frozen=True)
class Frame:
    index: int
    image: np.ndarray
    captured_at: float


class FrameSource(ABC):
    name: str = "source"

    @abstractmethod
    def read(self) -> Frame | None:
        """Next frame, or None when the source is exhausted."""

    def close(self) -> None:
        """Release the device. Safe to call twice."""


def _require_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for camera capture")


class WebcamSource(FrameSource):
    """Laptop webcam. ``CAP_DSHOW`` avoids a multi-second open on Windows."""

    name = "webcam"

    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        _require_cv2()
        self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera index {index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Drop the internal buffer so we always analyse the newest frame available
        # rather than a stale one, which matters for latency measurements.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._index = 0

    def read(self) -> Frame | None:
        ok, image = self._cap.read()
        if not ok:
            return None
        self._index += 1
        return Frame(self._index, image, time.monotonic())

    def close(self) -> None:
        self._cap.release()


class FileSource(FrameSource):
    """Recorded clip. Returns None at end of file."""

    name = "file"

    def __init__(self, path: str) -> None:
        _require_cv2()
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self._index = 0

    def read(self) -> Frame | None:
        ok, image = self._cap.read()
        if not ok:
            return None
        self._index += 1
        return Frame(self._index, image, time.monotonic())

    def close(self) -> None:
        self._cap.release()


class Esp32StreamSource(FrameSource):
    """The ESP32-CAM's MJPEG stream, parsed straight from the HTTP chunk stream.

    The camera emits ``Content-Length`` framed JPEGs between a multipart boundary.
    We locate the JPEG markers in the byte stream instead of trusting the headers,
    which survives the occasional truncated frame without derailing the reader.
    """

    name = "esp32"

    #: Give up after this many consecutive failed decodes.
    max_decode_failures = 25

    def __init__(self, url: str, timeout_s: float = 5.0) -> None:
        _require_cv2()
        self.url = url
        self._response = urllib.request.urlopen(url, timeout=timeout_s)
        self._buffer = bytearray()
        self._index = 0

    def read(self) -> Frame | None:
        failures = 0
        while failures < self.max_decode_failures:
            start = self._buffer.find(b"\xff\xd8")
            end = self._buffer.find(b"\xff\xd9", start + 2) if start != -1 else -1
            if start != -1 and end != -1:
                jpeg = bytes(self._buffer[start : end + 2])
                del self._buffer[: end + 2]
                image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    failures += 1
                    continue
                self._index += 1
                return Frame(self._index, image, time.monotonic())

            try:
                chunk = self._response.read(4096)
            except (OSError, http.client.HTTPException):
                return None  # camera hotspot dropped or stalled: end gracefully
            if not chunk:
                return None
            self._buffer += chunk
            # Guard against a boundary-less stream growing without limit.
            if len(self._buffer) > 4 * 1024 * 1024:
                del self._buffer[:-1024 * 1024]
            failures += 1
        return None

    def close(self) -> None:
        try:
            self._response.close()
        except Exception:
            pass


def open_source(cfg: CameraConfig) -> FrameSource:
    source = cfg.source.lower()
    if source == "webcam":
        return WebcamSource(cfg.index, cfg.width, cfg.height)
    if source == "file":
        if not cfg.file:
            raise ValueError("camera.source is 'file' but camera.file is unset")
        return FileSource(cfg.file)
    if source == "esp32":
        return Esp32StreamSource(cfg.esp32_url)
    raise ValueError(f"unknown camera source {cfg.source!r}")
