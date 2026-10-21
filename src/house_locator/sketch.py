"""Top-down roof-plan sketch of the target house, drawn from what the photos show.

The plan is described in house-relative coordinates: x along the ridge (0 = end A, 1 = end
B), y across (-1 = side A eave, +1 = side B eave). Rendering produces an RGBA image at a given
ground resolution and rotation, so it can be laid over or beside an orthophoto crop.
"""

from __future__ import annotations

import math
from typing import Literal

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

End = Literal["gable", "hip", "half_hip"]
Side = Literal["A", "B"]


class RoofWindow(BaseModel):
    side: Side
    along: float = Field(description="0..1 along the ridge from end A")
    kind: Literal["velux", "dormer"] = "velux"


class Chimney(BaseModel):
    along: float
    offset: float = 0.0  # across the ridge, -1..1; 0 = on the ridge


class BumpOut(BaseModel):
    side: Side
    start: float
    end: float
    depth_m: float
    roof: Literal["catslide", "flat", "own"] = "catslide"


class Deck(BaseModel):
    side: Side
    start: float
    end: float
    depth_m: float
    label: str = "deck"


class Feature(BaseModel):
    """Loose ground feature near the house: tree, drive, lawn, wall, pool."""

    kind: Literal["tree", "gravel", "lawn", "wall", "pool", "hedge", "palm"]
    x_m: float  # metres along the ridge axis from the house centre
    y_m: float  # metres across (positive towards side B)
    size_m: float = 3.0
    w_m: float | None = None
    h_m: float | None = None


class RoofPlan(BaseModel):
    length_m: float
    width_m: float
    end_a: End = "gable"
    end_b: End = "gable"
    pitch_deg: float = 45.0
    hip_run_m: float | None = None  # horizontal run of a hip; default width/2 (45°)
    chimneys: list[Chimney] = Field(default_factory=list)
    roof_windows: list[RoofWindow] = Field(default_factory=list)
    bumpouts: list[BumpOut] = Field(default_factory=list)
    decks: list[Deck] = Field(default_factory=list)
    features: list[Feature] = Field(default_factory=list)
    notes: str | None = None


COL = {
    "roof": (70, 70, 78, 255),
    "roof_b": (95, 95, 105, 255),
    "edge": (255, 255, 255, 255),
    "ridge": (255, 240, 120, 255),
    "velux": (200, 230, 255, 255),
    "dormer": (160, 160, 170, 255),
    "chimney": (240, 180, 120, 255),
    "deck": (120, 170, 230, 220),
    "bump": (90, 90, 100, 255),
    "tree": (40, 120, 50, 170),
    "palm": (60, 160, 70, 200),
    "gravel": (225, 215, 190, 220),
    "lawn": (140, 200, 110, 140),
    "wall": (210, 200, 180, 255),
    "pool": (60, 160, 230, 230),
    "hedge": (50, 100, 50, 200),
}


def render(
    plan: RoofPlan,
    m_per_px: float,
    rotation_deg: float = 0.0,
    margin_m: float = 12.0,
    flip: bool = False,
) -> Image.Image:
    """Render the plan north-up with the ridge rotated by `rotation_deg` (clockwise from east).
    `flip` mirrors side A/B. Output is RGBA with transparent background."""
    s = 1.0 / m_per_px
    L, W = plan.length_m, plan.width_m
    ext = max(L, W) / 2 + margin_m
    size = int(2 * ext * s) + 2
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = cy = size / 2
    ang = math.radians(rotation_deg)
    fy = -1.0 if flip else 1.0

    def P(x_m: float, y_m: float) -> tuple[float, float]:
        """House metres (x along ridge from centre, y across) -> pixel."""
        y_m *= fy
        xr = x_m * math.cos(ang) - y_m * math.sin(ang)
        yr = x_m * math.sin(ang) + y_m * math.cos(ang)
        return cx + xr * s, cy + yr * s

    def along(f: float) -> float:
        return -L / 2 + f * L

    def side_y(side: Side) -> float:
        return -W / 2 if side == "A" else W / 2

    # ground features first
    for f in plan.features:
        if f.kind in ("gravel", "lawn", "wall", "pool", "hedge"):
            w, h = f.w_m or f.size_m, f.h_m or f.size_m
            pts = [
                P(f.x_m - w / 2, f.y_m - h / 2),
                P(f.x_m + w / 2, f.y_m - h / 2),
                P(f.x_m + w / 2, f.y_m + h / 2),
                P(f.x_m - w / 2, f.y_m + h / 2),
            ]
            d.polygon(pts, fill=COL[f.kind])
    for f in plan.features:
        if f.kind in ("tree", "palm"):
            x, y = P(f.x_m, f.y_m)
            r = f.size_m / 2 * s
            d.ellipse([x - r, y - r, x + r, y + r], fill=COL[f.kind])

    # decks
    for k in plan.decks:
        y0 = side_y(k.side)
        y1 = y0 + (-k.depth_m if k.side == "A" else k.depth_m)
        pts = [
            P(along(k.start), y0),
            P(along(k.end), y0),
            P(along(k.end), y1),
            P(along(k.start), y1),
        ]
        d.polygon(pts, fill=COL["deck"], outline=COL["edge"])

    # bump-outs (drawn under the main roof)
    for b in plan.bumpouts:
        y0 = side_y(b.side)
        y1 = y0 + (-b.depth_m if b.side == "A" else b.depth_m)
        pts = [
            P(along(b.start), y0),
            P(along(b.end), y0),
            P(along(b.end), y1),
            P(along(b.start), y1),
        ]
        d.polygon(pts, fill=COL["bump"], outline=COL["edge"])

    # main roof: two slopes split by the ridge, hips drawn as triangles
    hip = plan.hip_run_m if plan.hip_run_m is not None else W / 2
    ra = hip if plan.end_a == "hip" else (hip / 2 if plan.end_a == "half_hip" else 0.0)
    rb = hip if plan.end_b == "hip" else (hip / 2 if plan.end_b == "half_hip" else 0.0)
    x0, x1 = -L / 2, L / 2
    slope_a = [P(x0, -W / 2), P(x1, -W / 2), P(x1 - rb, 0), P(x0 + ra, 0)]
    slope_b = [P(x0, W / 2), P(x1, W / 2), P(x1 - rb, 0), P(x0 + ra, 0)]
    d.polygon(slope_a, fill=COL["roof"], outline=COL["edge"])
    d.polygon(slope_b, fill=COL["roof_b"], outline=COL["edge"])
    if ra:
        d.polygon(
            [P(x0, -W / 2), P(x0, W / 2), P(x0 + ra, 0)], fill=COL["roof_b"], outline=COL["edge"]
        )
    if rb:
        d.polygon(
            [P(x1, -W / 2), P(x1, W / 2), P(x1 - rb, 0)], fill=COL["roof"], outline=COL["edge"]
        )
    d.line([P(x0 + ra, 0), P(x1 - rb, 0)], fill=COL["ridge"], width=max(2, int(0.3 * s)))

    # roof windows: ~0.8 x 1.2 m, set mid-slope
    for w in plan.roof_windows:
        xm = along(w.along)
        ym = side_y(w.side) * 0.55
        ww, hh = (0.8, 1.2) if w.kind == "velux" else (1.6, 1.6)
        pts = [
            P(xm - ww / 2, ym - hh / 2),
            P(xm + ww / 2, ym - hh / 2),
            P(xm + ww / 2, ym + hh / 2),
            P(xm - ww / 2, ym + hh / 2),
        ]
        d.polygon(pts, fill=COL[w.kind], outline=COL["edge"])

    # chimneys ~0.6 m square
    for c in plan.chimneys:
        xm, ym = along(c.along), c.offset * W / 2
        pts = [
            P(xm - 0.35, ym - 0.35),
            P(xm + 0.35, ym - 0.35),
            P(xm + 0.35, ym + 0.35),
            P(xm - 0.35, ym + 0.35),
        ]
        d.polygon(pts, fill=COL["chimney"], outline=(60, 30, 10, 255))

    # end labels
    for f, label in ((0.0, plan.end_a[0].upper()), (1.0, plan.end_b[0].upper())):
        x, y = P(along(f) + (1.2 if f == 0 else -1.2), 0)
        d.text((x - 3, y - 5), label, fill=(255, 255, 255, 255))
    return img
