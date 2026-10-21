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
        body = {
            "model": self.model,
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {"temperature": 0},
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [encode_image(p) for p in images],
                }
            ],
        }
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.host}/api/chat", json=body)
            r.raise_for_status()
        content = r.json()["message"]["content"]
        return schema.model_validate(json.loads(content))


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
