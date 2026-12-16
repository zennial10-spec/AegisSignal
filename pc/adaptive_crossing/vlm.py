"""Optional vision-language advisory layer (never in the timing path).

A VLM can add context a detector cannot: "two people at the kerb, one with a
white cane; a van is stopped partly on the crossing". That is useful for a human
reviewer reading the log, so it belongs here as an *annotation*. It must never
delay or change a signal decision:

* inference runs on a background worker thread; the crossing loop only copies a
  frame into a one-slot mailbox (latest frame wins, older pending work is dropped)
* results are drained by the controller on the main thread and written as
  ordinary advisory ``safety`` events (``vlm_advisory``), with ``review_required``
* failures produce a single advisory ``vlm_error`` event and leave the loop alone
* the prompt forbids identity, age, gender, ethnicity and intent inference; the
  output is a scene note, not a suspicion score and not an automatic report

The local backend uses Hugging Face ``transformers`` lazily, so the package
imports and the whole test suite run without a model download or a GPU.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

DEFAULT_PROMPT = (
    "Describe this pedestrian-crossing image in one short sentence. Mention people "
    "and vehicles only if visible. Do not identify anyone or judge intent."
)


@dataclass(frozen=True)
class VlmConfig:
    #: Off by default: enables only when requested (config or ``run --vlm``).
    enabled: bool = False
    #: Any small image-text-to-text causal model works; SmolVLM-256M is ~0.5 GB.
    model: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    #: auto | cpu | cuda | cuda:0 ...
    device: str = "auto"
    max_new_tokens: int = 48
    #: Seconds between periodic scene notes (<= 0 disables periodic asks).
    interval_s: float = 10.0
    prompt: str = DEFAULT_PROMPT
    #: Safety event kinds that trigger an extra (coalesced) note.
    trigger_kinds: tuple[str, ...] = (
        "overspeed",
        "conflict",
        "near_miss",
        "possible_incident",
        "pedestrian_down",
        "emergency_vehicle",
    )


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _frame_to_pil(image: np.ndarray):
    from PIL import Image

    array = np.asarray(image)
    if array.ndim == 2:
        return Image.fromarray(array).convert("RGB")
    # OpenCV frames are BGR; PIL expects RGB.
    return Image.fromarray(array[..., :3][..., ::-1])


class TransformersVlmBackend:
    """Lazy local Hugging Face image-text-to-text backend."""

    def __init__(self, cfg: VlmConfig) -> None:
        self.cfg = cfg
        self._processor = None
        self._model = None
        self._torch = None
        self.device = _resolve_device(cfg.device)
        self.load_s: float | None = None
        self.last_infer_s: float | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        started = time.monotonic()
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.cfg.model)
        dtype = torch.float32
        if self.device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.cfg.model, dtype=dtype
        )
        self._model.to(self.device)
        self._model.eval()
        self.load_s = round(time.monotonic() - started, 3)

    def _generate(self, image: np.ndarray) -> str:
        torch = self._torch or __import__("torch")
        pil = _frame_to_pil(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.cfg.prompt},
                ],
            }
        ]
        processor = self._processor
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[pil], return_tensors="pt")
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device)
        else:
            inputs = {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in dict(inputs).items()
            }
        with torch.no_grad():
            generated = self._model.generate(
                **inputs, max_new_tokens=int(self.cfg.max_new_tokens), do_sample=False
            )
        input_ids = inputs["input_ids"] if "input_ids" in inputs else inputs.get("input_ids")
        if input_ids is not None and generated.ndim == 2:
            generated = generated[:, input_ids.shape[-1]:]
        text = processor.batch_decode(generated, skip_special_tokens=True)[0]
        return " ".join(str(text).split())

    def __call__(self, image: np.ndarray) -> str:
        self._load()
        started = time.perf_counter()
        try:
            return self._generate(image)
        finally:
            self.last_infer_s = round(time.perf_counter() - started, 3)


def _event_from_text(
    text: str, reason: str, model: str, latency_s: float
) -> dict:
    return {
        "kind": "vlm_advisory",
        "severity": "info",
        "message": text or "VLM returned an empty description",
        "text": text,
        "reason": reason,
        "model": model,
        "latency_s": round(latency_s, 3),
        "advisory_only": True,
        "review_required": True,
    }


class VlmAdvisor:
    """One-slot async VLM annotator that never blocks the crossing loop."""

    def __init__(
        self,
        cfg: VlmConfig,
        infer: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        self.cfg = cfg
        self._infer = infer or TransformersVlmBackend(cfg)
        self._cond = threading.Condition()
        self._pending: tuple[np.ndarray, str] | None = None
        self._results: deque[dict] = deque(maxlen=32)
        self._closed = False
        self.runs = 0
        self.errors = 0
        self.dropped = 0
        self.last_latency_s: float | None = None
        self.last_text: str | None = None
        self.last_error: str | None = None
        self._thread = threading.Thread(target=self._worker, name="vlm-advisor", daemon=True)
        self._thread.start()

    def submit(self, image: np.ndarray, reason: str = "periodic") -> bool:
        """Queue the latest frame for annotation; older unstarted work is dropped."""
        if image is None:
            return False
        with self._cond:
            if self._closed:
                return False
            if self._pending is not None:
                self.dropped += 1
            # Copy now: a camera source may reuse its frame buffer.
            self._pending = (image.copy(), str(reason))
            self._cond.notify()
        return True

    def _worker(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._closed:
                    self._cond.wait()
                if self._closed and self._pending is None:
                    return
                job = self._pending
                self._pending = None
            image, reason = job
            started = time.monotonic()
            try:
                text = " ".join(str(self._infer(image) or "").split())
                latency = time.monotonic() - started
                event = _event_from_text(text, reason, self.cfg.model, latency)
                with self._cond:
                    self.runs += 1
                    self.last_latency_s = round(latency, 3)
                    self.last_text = text
                    self._results.append(event)
            except Exception as exc:  # advisory only: never propagate
                with self._cond:
                    self.errors += 1
                    self.last_error = str(exc)
                    self._results.append(
                        {
                            "kind": "vlm_error",
                            "severity": "info",
                            "message": f"VLM unavailable: {exc}",
                            "reason": reason,
                            "model": self.cfg.model,
                            "advisory_only": True,
                        }
                    )

    def analyze_sync(self, image: np.ndarray, reason: str = "manual") -> dict:
        """Synchronous helper for tools/tests; not used by the session loop."""
        started = time.monotonic()
        try:
            text = " ".join(str(self._infer(image) or "").split())
            latency = time.monotonic() - started
            event = _event_from_text(text, reason, self.cfg.model, latency)
            with self._cond:
                self.runs += 1
                self.last_latency_s = round(latency, 3)
                self.last_text = text
            return event
        except Exception as exc:
            with self._cond:
                self.errors += 1
                self.last_error = str(exc)
            return {
                "kind": "vlm_error",
                "severity": "info",
                "message": f"VLM unavailable: {exc}",
                "reason": reason,
                "model": self.cfg.model,
                "advisory_only": True,
            }

    def drain(self) -> list[dict]:
        with self._cond:
            out = list(self._results)
            self._results.clear()
            return out

    def status(self) -> dict:
        with self._cond:
            return {
                "model": self.cfg.model,
                "runs": self.runs,
                "errors": self.errors,
                "dropped": self.dropped,
                "pending": self._pending is not None,
                "last_latency_s": self.last_latency_s,
                "last_text": self.last_text,
                "last_error": self.last_error,
            }

    def close(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._closed = True
            self._pending = None
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
