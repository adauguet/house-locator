"""Phase 3: extract HouseAttributes from ground photos with a VLM."""

from __future__ import annotations

import json
from pathlib import Path

from .attributes import HouseAttributes
from .vlm import VLM

PROMPT = """You are helping locate a house in France from photographs. All the photos show the
same property. Fill the JSON schema from the description you just wrote and the photos.

Rules:
- The JSON must agree with your description: if you wrote "terraced", building_type is
  "terraced"; if you mentioned a garage or shutters, report them.
- Fill every field. Pick the best matching option whenever the photos show it; use
  "unknown" or null only when it is genuinely not visible in any photo.
- A flat roof has roof_form "flat"; its roof_material is then "concrete", "metal", "other"
  or "unknown", never a tile.
- storeys counts above-ground levels including the ground floor; a roof with dormers or
  roof windows is attic_converted, not an extra storey.
- roof_material: tile_canal = rounded Roman/Mediterranean tiles, tile_flat = flat interlocking
  tiles, slate = thin dark grey plates.
- footprint_shape is the plan view you infer from the volumes (rectangular, L, etc.).
- frontage_m is your estimate of the main facade width in metres.
- visible_text: any readable text (house number, street sign, shop name, plate).
- landmarks: anything in the background that could be located (church tower, hill, river,
  pylon, distinctive neighbouring building).
- confidence: a 0..1 value per field you filled.
Answer only with JSON."""


def describe_photos(photos: list[Path], vlm: VLM, facts: dict | None = None) -> HouseAttributes:
    attrs = vlm.extract(photos, PROMPT, HouseAttributes)
    if facts:
        attrs = attrs.merge_facts(facts)
    return attrs


def load_facts(path: Path | None) -> dict:
    if path is None:
        return {}
    return json.loads(path.read_text())
