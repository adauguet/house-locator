"""Vision-language model interface. One backend for now (Ollama, local and free); the
protocol lets a paid API drop in later with a one-line config change."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Protocol, TypeVar

import httpx
from PIL import Image, ImageOps
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "ollama:qwen3-vl:8b"
MAX_SIDE = 1280


class VLM(Protocol):
    name: str

    def extract(self, images: list[Path], prompt: str, schema: type[T]) -> T: ...


class OllamaVLM:
    def __init__(self, model: str = "qwen3-vl:8b", host: str | None = None, timeout: float = 600):
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def extract(self, images: list[Path], prompt: str, schema: type[T]) -> T:
        """Two passes: a free-text description first (small models reason better in prose),
        then the JSON, constrained by the schema with every field required so nothing is
        silently skipped."""
        imgs = [encode_image(p) for p in images]
        description = self._chat(
            [{"role": "user", "content": DESCRIBE_FIRST, "images": imgs}], fmt=None
        )
        messages = [
            {"role": "user", "content": DESCRIBE_FIRST, "images": imgs},
            {"role": "assistant", "content": description},
            {"role": "user", "content": prompt},
        ]
        content = self._chat(messages, fmt=_all_required(schema.model_json_schema()))
        return schema.model_validate(json.loads(content))

    def _chat(self, messages: list[dict], fmt: dict | None) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": messages,
        }
        if fmt is not None:
            body["format"] = fmt
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.host}/api/chat", json=body)
            r.raise_for_status()
        return r.json()["message"]["content"]


DESCRIBE_FIRST = """Describe this property in detail, as an expert surveyor would: building type
(detached, semi-detached, terraced, apartment), number of above-ground storeys, roof form
and material and colour, wall material and colour, shutters and their colour, garage,
pool, outbuildings, garden surface, trees, fence or wall at the street, the plan shape you
infer from the volumes, the approximate width of the main facade in metres, slope of the
ground, any readable text (house numbers, street signs, plates), and anything in the
background that could help locate it (church tower, hills, water, pylons, distinctive
neighbours). Be concrete and say explicitly when something is not visible."""


def _all_required(schema: dict) -> dict:
    """Mark every top-level property required so the model emits each field explicitly."""
    schema = dict(schema)
    schema["required"] = list(schema.get("properties", {}).keys())
    return schema


def get_vlm(spec: str | None = None) -> VLM:
    """Resolve "backend:model" (default from HOUSE_LOCATOR_VLM or DEFAULT_MODEL)."""
    spec = spec or os.environ.get("HOUSE_LOCATOR_VLM") or DEFAULT_MODEL
    backend, _, model = spec.partition(":")
    if backend == "ollama":
        return OllamaVLM(model or "qwen3-vl:8b")
    raise ValueError(f"Unknown VLM backend '{backend}' (available: ollama)")


def encode_image(path: Path, max_side: int = MAX_SIDE) -> str:
    """Downscale, fix EXIF orientation, strip metadata, return base64 JPEG."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")
