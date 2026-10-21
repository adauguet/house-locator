"""Visual debugging: a crop with the plot and building outlines and the feature masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage

from . import imagery, ortho
from .parcels import assign_to_parcels
from .store import CommuneStore


def save_crop(store: CommuneStore, plot: shapely.Geometry, parcel_ids: str, path: Path) -> None:
    pids = set(parcel_ids.split(","))
    parcels = store.read_layer("parcelles")[["id", "geometry"]]
    cad = store.read_layer("batiments_cadastre")
    cad = cad[cad["type"] == "01"].reset_index(drop=True)
    cad["parcel_id"] = assign_to_parcels(parcels, cad)["parcel_id"].reindex(cad.index)
    mine = cad[cad["parcel_id"].isin(pids)]
    main = None if len(mine) == 0 else mine.loc[mine["area_m2"].idxmax()].geometry

    crop = ortho.crop(plot, margin_m=8)
    scale = 3
    img = Image.fromarray(crop.image).resize(
        (crop.image.shape[1] * scale, crop.image.shape[0] * scale), Image.NEAREST
    )
    draw = ImageDraw.Draw(img, "RGBA")

    # masks
    plot_mask = imagery.rasterize(crop, [plot])
    bld = (
        imagery.rasterize(crop, list(mine.geometry.values))
        if len(mine)
        else np.zeros_like(plot_mask)
    )
    ground = plot_mask & ~ndimage.binary_dilation(bld, iterations=2)
    h, s, v = imagery.rgb_to_hsv(crop.image)
    blue = (h >= 170) & (h <= 230) & (s >= 0.25) & (v >= 0.45) & ground
    veg = imagery.vegetation_mask(crop.image) & ground
    overlay = np.zeros((*plot_mask.shape, 4), dtype=np.uint8)
    overlay[veg] = (0, 255, 0, 70)
    overlay[blue] = (0, 128, 255, 160)
    ov = Image.fromarray(overlay).resize(img.size, Image.NEAREST)
    img.paste(ov, (0, 0), ov)

    def outline(g: shapely.Geometry, colour: tuple, width: int) -> None:
        pg = crop.to_pixels(g)
        for poly in getattr(pg, "geoms", [pg]):
            if poly.geom_type != "Polygon":
                continue
            pts = [(x * scale, y * scale) for x, y in poly.exterior.coords]
            draw.line(pts, fill=colour, width=width)

    outline(plot, (255, 255, 0, 255), 3)
    for g in mine.geometry.values:
        outline(g, (255, 0, 0, 255), 2)
    if main is not None:
        outline(main, (255, 0, 255, 255), 3)
    draw.text((6, 6), parcel_ids, fill=(255, 255, 255, 255))
    img.save(path)
