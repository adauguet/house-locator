"""Contact sheets: orthophoto crop of a candidate beside the roof-plan sketch, rotated to the
candidate's main building axis (both ridge directions and both mirror images), for a human
to compare like a surveyor would."""

from __future__ import annotations

import math
from pathlib import Path

import shapely
from PIL import Image, ImageDraw

from . import ortho, sketch
from .parcels import assign_to_parcels
from .store import CommuneStore

SCALE = 3  # upscale factor for the crop


def building_axis_deg(poly: shapely.Polygon) -> float:
    """Orientation of the long side of the minimum rotated rectangle, degrees clockwise
    from image east (pixel space has y down, so the sign matches PIL drawing)."""
    rect = shapely.minimum_rotated_rectangle(poly)
    xs, ys = rect.exterior.coords.xy
    a = (xs[1] - xs[0], ys[1] - ys[0])
    b = (xs[2] - xs[1], ys[2] - ys[1])
    v = a if math.hypot(*a) >= math.hypot(*b) else b
    # Map (EPSG:2154 x east, y north) -> pixel (x east, y south): negate dy.
    return math.degrees(math.atan2(-v[1], v[0]))


def sheet(
    store: CommuneStore,
    parcel_ids: str,
    plan: sketch.RoofPlan,
    out: Path,
    margin_m: float = 18.0,
) -> Path:
    pids = set(parcel_ids.split(","))
    parcels = store.read_layer("parcelles").set_index("id")
    plot = parcels.loc[list(pids)].geometry.union_all()
    cad = store.read_layer("batiments_cadastre")
    cad = cad[cad["type"] == "01"].reset_index(drop=True)
    cad["parcel_id"] = assign_to_parcels(parcels.reset_index()[["id", "geometry"]], cad)[
        "parcel_id"
    ].reindex(cad.index)
    mine = cad[cad["parcel_id"].isin(pids)]
    main = None if len(mine) == 0 else mine.loc[mine["area_m2"].idxmax()].geometry

    crop = ortho.crop(plot, margin_m=margin_m)
    im = Image.fromarray(crop.image).convert("RGBA")
    im = im.resize((im.width * SCALE, im.height * SCALE), Image.LANCZOS)
    d = ImageDraw.Draw(im)

    def outline(g: shapely.Geometry, colour: tuple, width: int) -> None:
        pg = crop.to_pixels(g)
        for poly in getattr(pg, "geoms", [pg]):
            if poly.geom_type == "Polygon":
                d.line(
                    [(x * SCALE, y * SCALE) for x, y in poly.exterior.coords],
                    fill=colour,
                    width=width,
                )

    outline(plot, (255, 230, 0, 255), 3)
    for g in mine.geometry.values:
        outline(g, (255, 60, 60, 255), 2)

    m_per_px = crop.ground_res / SCALE
    angle = building_axis_deg(main) if main is not None else 0.0
    variants = []
    for rot, flip in ((angle, False), (angle + 180, False), (angle, True), (angle + 180, True)):
        variants.append(sketch.render(plan, m_per_px, rot, margin_m=6.0, flip=flip))
    # Also an overlay of variant 0 on the crop at the main building centroid, semi-transparent.
    over = im.copy()
    if main is not None:
        c = crop.to_pixels(main.centroid)
        sk = variants[0]
        a = sk.copy()
        a.putalpha(a.getchannel("A").point(lambda v: int(v * 0.55)))
        over.alpha_composite(a, (int(c.x * SCALE - sk.width / 2), int(c.y * SCALE - sk.height / 2)))

    h = max(im.height, max(v.height for v in variants))
    tile_w = max(v.width for v in variants)
    sheet_img = Image.new("RGBA", (im.width * 2 + tile_w * 2 + 50, h + 30), (25, 25, 25, 255))
    sheet_img.paste(im, (0, 30))
    sheet_img.paste(over, (im.width + 10, 30))
    x = im.width * 2 + 20
    for i, v in enumerate(variants):
        sheet_img.paste(v, (x + (i % 2) * (tile_w + 10), 30 + (i // 2) * (h // 2)), v)
    dd = ImageDraw.Draw(sheet_img)
    main_area = 0.0 if main is None else main.area
    dd.text(
        (6, 8),
        f"{parcel_ids}  axis {angle:.0f}°  plot {plot.area:.0f} m²  main {main_area:.0f} m²",
        fill=(255, 255, 255, 255),
    )
    dd.text(
        (im.width * 2 + 24, 8),
        "sketch: ridge aligned / +180 / mirrored / mirrored+180",
        fill=(255, 255, 255, 255),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet_img.convert("RGB").save(out)
    return out
