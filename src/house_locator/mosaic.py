"""Thumbnail grids of many candidates for fast human scanning."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import shapely
from PIL import Image, ImageDraw

from . import ortho


def mosaic(
    items: Iterable[tuple[str, shapely.Geometry, shapely.Geometry | None]],
    out_dir: Path,
    *,
    cols: int = 5,
    rows: int = 4,
    window_m: float = 44.0,
    scale: int = 2,
    prefix: str = "mosaic",
) -> list[Path]:
    """Each item is (label, plot geometry, main building geometry) in EPSG:2154.
    Every tile is a fixed `window_m` square centred on the main building (or plot)."""
    items = list(items)
    paths: list[Path] = []
    per = cols * rows
    out_dir.mkdir(parents=True, exist_ok=True)
    tile_px = None
    for page in range(math.ceil(len(items) / per)):
        chunk = items[page * per : (page + 1) * per]
        tiles = []
        for label, plot, main in chunk:
            centre = (main or plot).centroid
            half = window_m / 2
            box = shapely.box(centre.x - half, centre.y - half, centre.x + half, centre.y + half)
            crop = ortho.crop(box, margin_m=0)
            im = Image.fromarray(crop.image).convert("RGB")
            im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            for g, col, w in ((plot, (255, 230, 0), 2), (main, (255, 60, 60), 2)):
                if g is None:
                    continue
                pg = crop.to_pixels(g)
                for poly in getattr(pg, "geoms", [pg]):
                    if poly.geom_type == "Polygon":
                        d.line(
                            [(x * scale, y * scale) for x, y in poly.exterior.coords],
                            fill=col,
                            width=w,
                        )
            d.rectangle([0, 0, im.width, 14], fill=(0, 0, 0))
            d.text((3, 2), label, fill=(255, 255, 255))
            tiles.append(im)
        if not tiles:
            continue
        tile_px = tile_px or max(max(t.width for t in tiles), max(t.height for t in tiles))
        sheet = Image.new("RGB", (cols * tile_px, rows * tile_px), (20, 20, 20))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * tile_px, (i // cols) * tile_px))
        p = out_dir / f"{prefix}_{page + 1:02d}.png"
        sheet.save(p)
        paths.append(p)
    return paths
