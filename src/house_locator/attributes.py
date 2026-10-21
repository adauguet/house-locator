"""The attribute schema shared by photo extraction (phase 3) and candidate scoring (phases 4-5).

Every categorical field has an "unknown" value: the model must not guess what it cannot see.
`confidence` maps field names to 0..1.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BuildingType = Literal["detached", "semi_detached", "terraced", "apartment", "other", "unknown"]
RoofForm = Literal["gable", "hip", "flat", "mono_pitch", "mansard", "complex", "unknown"]
RoofMaterial = Literal[
    "tile_canal",
    "tile_flat",
    "tile_other",
    "slate",
    "metal",
    "concrete",
    "thatch",
    "other",
    "unknown",
]
Colour = Literal["red", "orange", "brown", "grey", "black", "white", "beige", "other", "unknown"]
WallMaterial = Literal["render", "stone", "brick", "wood", "concrete", "other", "unknown"]
Shutters = Literal["none", "wood", "metal", "roller", "unknown"]
Garage = Literal["attached", "detached", "none", "unknown"]
Garden = Literal["lawn", "gravel", "paved", "mixed", "none", "unknown"]
Trees = Literal["none", "few", "many", "unknown"]
Fence = Literal["wall", "hedge", "wire", "wood", "railing", "none", "unknown"]
Shape = Literal["rectangular", "square", "L", "U", "T", "complex", "unknown"]
Terrain = Literal["flat", "sloped", "unknown"]


class HouseAttributes(BaseModel):
    building_type: BuildingType = "unknown"
    storeys: int | None = Field(None, description="Above-ground levels including the ground floor")
    attic_converted: bool | None = Field(None, description="Roof windows or dormers visible")
    roof_form: RoofForm = "unknown"
    roof_material: RoofMaterial = "unknown"
    roof_colour: Colour = "unknown"
    wall_material: WallMaterial = "unknown"
    wall_colour: Colour = "unknown"
    shutters: Shutters = "unknown"
    shutter_colour: Colour = "unknown"
    pool: bool | None = None
    garage: Garage = "unknown"
    outbuildings: int | None = Field(None, description="Sheds, garages, pool houses visible")
    garden: Garden = "unknown"
    trees: Trees = "unknown"
    fence: Fence = "unknown"
    footprint_shape: Shape = "unknown"
    frontage_m: float | None = Field(None, description="Estimated width of the main facade")
    terrain: Terrain = "unknown"
    visible_text: list[str] = Field(default_factory=list, description="Signs, numbers, names")
    landmarks: list[str] = Field(
        default_factory=list, description="Church tower, hills, water, pylons, notable neighbours"
    )
    region_hints: str | None = Field(None, description="Why the style suggests a region, if any")
    confidence: dict[str, float] = Field(default_factory=dict)
    notes: str | None = None

    def merge_facts(self, facts: dict) -> HouseAttributes:
        """Apply user-supplied overrides (known facts beat model guesses)."""
        data = self.model_dump()
        for k, v in facts.items():
            if k not in data:
                raise KeyError(f"Unknown attribute: {k}")
            data[k] = v
            data["confidence"][k] = 1.0
        return HouseAttributes.model_validate(data)
