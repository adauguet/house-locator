"""Attributes of each candidate computed from the store, without imagery.

Imagery-derived fields (roof colour, garden, trees, pool, fence, walls, shutters) stay None
until phase 4 fills them; the scorer skips fields unknown on either side.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pydantic import BaseModel

from . import imagery, ortho
from .attributes import BuildingType, Colour, Garden, RoofMaterial, Shape, Terrain, Trees
from .parcels import assign_to_parcels
from .store import CommuneStore

TOUCH_DISTANCE_M = 0.3  # buildings closer than this are considered attached
STOREY_HEIGHT_M = 3.1
SLOPE_THRESHOLD_M = 1.5  # ground altitude range across the building footprint


class CandidateAttributes(BaseModel):
    building_type: BuildingType | None = None
    storeys: int | None = None
    roof_material: RoofMaterial | None = None
    footprint_shape: Shape | None = None
    frontage_m: float | None = None
    outbuildings: int | None = None
    terrain: Terrain | None = None
    # imagery (phase 4)
    pool: bool | None = None
    roof_colour: Colour | None = None
    garden: Garden | None = None
    trees: Trees | None = None
    pool_area_m2: float | None = None
    vegetation_fraction: float | None = None
    # provenance, for the report
    main_building_area: float | None = None
    height_m: float | None = None
    attached_neighbours: int | None = None
    dwellings: int | None = None
    roof_code: str | None = None


# BD TOPO roof codes come from the cadastral tax files (variable dmatto). The first digit is
# the main material, the second a secondary one ("13" = tiles with some zinc). Decoding by
# the first digit is a reading of the data, not of an official table (the IGN spec PDF was
# unreachable when this was written): tiles dominate everywhere, 40 clusters on flat-roofed
# apartment blocks.
ROOF_BY_DIGIT: dict[str, RoofMaterial] = {
    "1": "tile_other",
    "2": "slate",
    "3": "metal",
    "4": "concrete",
    "9": "other",
}


def decode_roof(code: str | None) -> RoofMaterial | None:
    if not code or not code.strip():
        return None
    code = code.strip()
    first = code[0] if code[0] != "0" else code[1:2]
    return ROOF_BY_DIGIT.get(first)  # "00" -> None (unknown)


def footprint_shape(poly: shapely.Polygon) -> Shape:
    """Classify a building outline from its rectangularity and corner count."""
    if poly.is_empty or poly.area < 1:
        return "unknown"
    # Cadastre outlines carry many sub-metre steps; smooth them before counting corners.
    simple = poly.simplify(1.5, preserve_topology=True)
    if simple.geom_type != "Polygon":
        return "complex"
    rect = shapely.minimum_rotated_rectangle(poly)
    rectangularity = poly.area / rect.area if rect.area else 0
    corners = len(simple.exterior.coords) - 1
    if rectangularity >= 0.88:
        a, b = _rect_sides(rect)
        return "square" if min(a, b) / max(a, b) > 0.85 else "rectangular"
    if corners == 6:
        return "L"
    if corners == 8 and rectangularity < 0.85:
        # Notches = pieces of the convex hull not covered by the outline: U has one, T two.
        notches = shapely.get_num_geometries(simple.convex_hull.difference(simple))
        return "U" if notches == 1 else "T"
    return "complex"


def _rect_sides(rect: shapely.Polygon) -> tuple[float, float]:
    xs, ys = rect.exterior.coords.xy
    a = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
    b = math.hypot(xs[2] - xs[1], ys[2] - ys[1])
    return a, b


def compute(
    store: CommuneStore,
    candidates: gpd.GeoDataFrame,
    *,
    use_imagery: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> list[CandidateAttributes]:
    """One CandidateAttributes per candidate row, in order.

    With `use_imagery`, a BD ORTHO crop is fetched per candidate (cached tiles) and the
    pool / roof colour / garden / trees fields are filled from it."""
    parcels = store.read_layer("parcelles")[["id", "geometry"]]
    cad = store.read_layer("batiments_cadastre")
    cad = cad[cad["type"] == "01"].reset_index(drop=True)
    cad_parcel = assign_to_parcels(parcels, cad)[["parcel_id"]].reindex(cad.index)
    cad["parcel_id"] = cad_parcel["parcel_id"]
    light = store.read_layer("batiments_cadastre")
    light = light[light["type"] != "01"]
    light_parcel = assign_to_parcels(parcels, light)["parcel_id"] if len(light) else pd.Series()

    topo = None
    if "batiments_bdtopo" in store.layers():
        topo = store.read_layer("batiments_bdtopo").reset_index(drop=True)
        topo["parcel_id"] = assign_to_parcels(parcels, topo)["parcel_id"].reindex(topo.index)

    tree = shapely.STRtree(cad.geometry.values)
    out = []
    for i, (_, c) in enumerate(candidates.iterrows()):
        pids = set(c["parcel_ids"].split(","))
        mine = cad[cad["parcel_id"].isin(pids)]
        attrs = CandidateAttributes()
        main = None
        if len(mine):
            main = mine.loc[mine["area_m2"].idxmax()]
            attrs.main_building_area = float(main["area_m2"])
            attrs.footprint_shape = footprint_shape(main.geometry)
            attrs.frontage_m = round(
                max(_rect_sides(shapely.minimum_rotated_rectangle(main.geometry))), 1
            )
            near = tree.query(main.geometry, predicate="dwithin", distance=TOUCH_DISTANCE_M)
            others = cad.iloc[near]
            others = others[~others["parcel_id"].isin(pids) & others["parcel_id"].notna()]
            attrs.attached_neighbours = int(len(others))
            n_light = int((light_parcel.isin(pids)).sum()) if len(light_parcel) else 0
            attrs.outbuildings = int(len(mine) - 1 + n_light)
        if topo is not None:
            t = topo[topo["parcel_id"].isin(pids)]
            if len(t):
                tb = t.loc[t["area_m2"].idxmax()]
                _fill_from_topo(attrs, tb)
        attrs.building_type = _building_type(attrs)
        if use_imagery:
            _fill_from_imagery(
                attrs,
                c.geometry,
                list(mine.geometry.values),
                None if main is None else main.geometry,
            )
        out.append(attrs)
        if progress:
            progress(i + 1, len(candidates))
    return out


def _fill_from_imagery(
    attrs: CandidateAttributes,
    plot: shapely.Geometry,
    buildings: list[shapely.Geometry],
    main: shapely.Geometry | None,
) -> None:
    crop = ortho.crop(plot)
    f = imagery.features(crop, plot, buildings, main)
    attrs.pool = f.pool
    attrs.pool_area_m2 = f.pool_area_m2 if f.pool else None
    attrs.roof_colour = f.roof_colour
    attrs.garden = f.garden
    attrs.trees = f.trees
    attrs.vegetation_fraction = f.vegetation_fraction


def _fill_from_topo(attrs: CandidateAttributes, tb: pd.Series) -> None:
    h = tb.get("hauteur")
    attrs.height_m = None if _isna(h) else float(h)
    et = tb.get("nombre_d_etages")
    if not _isna(et):
        attrs.storeys = int(et)  # BD TOPO counts levels including the ground floor
    elif attrs.height_m:
        attrs.storeys = max(1, round(attrs.height_m / STOREY_HEIGHT_M))
    attrs.roof_code = (
        None if _isna(tb.get("materiaux_de_la_toiture")) else str(tb["materiaux_de_la_toiture"])
    )
    attrs.roof_material = decode_roof(attrs.roof_code)
    lg = tb.get("nombre_de_logements")
    attrs.dwellings = None if _isna(lg) else int(lg)
    lo, hi = tb.get("altitude_minimale_sol"), tb.get("altitude_maximale_sol")
    if not _isna(lo) and not _isna(hi):
        attrs.terrain = "sloped" if float(hi) - float(lo) >= SLOPE_THRESHOLD_M else "flat"


def _building_type(a: CandidateAttributes) -> BuildingType | None:
    if a.dwellings is not None and a.dwellings >= 3:
        return "apartment"
    if a.attached_neighbours is None:
        return None
    return {0: "detached", 1: "semi_detached"}.get(a.attached_neighbours, "terraced")


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA
