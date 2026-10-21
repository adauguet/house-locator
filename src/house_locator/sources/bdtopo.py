"""IGN BD TOPO buildings via the Géoplateforme WFS (keyless, paged)."""

from __future__ import annotations

from collections.abc import Callable

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

from ..config import CRS_METRIC, CRS_WGS84
from ..http import client

WFS = "https://data.geopf.fr/wfs/ows"
LAYER = "BDTOPO_V3:batiment"
PAGE = 5000  # server-side cap per request

KEEP = [
    "cleabs",
    "nature",
    "usage_1",
    "usage_2",
    "construction_legere",
    "etat_de_l_objet",
    "date_d_apparition",
    "nombre_de_logements",
    "nombre_d_etages",
    "materiaux_des_murs",
    "materiaux_de_la_toiture",
    "hauteur",
    "altitude_minimale_sol",
    "altitude_maximale_sol",
    "altitude_maximale_toit",
    "origine_du_batiment",
    "identifiants_rnb",
]


def fetch_batiments(
    boundary: gpd.GeoDataFrame,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> gpd.GeoDataFrame:
    """All BD TOPO buildings intersecting `boundary` (a one-row GeoDataFrame in Lambert-93)."""
    minx, miny, maxx, maxy = boundary.to_crs(CRS_WGS84).total_bounds
    bbox = f"{minx},{miny},{maxx},{maxy},CRS:84"
    frames: list[gpd.GeoDataFrame] = []
    start, matched = 0, None
    with client(timeout=300.0) as c:
        while True:
            r = c.get(
                WFS,
                params={
                    "SERVICE": "WFS",
                    "VERSION": "2.0.0",
                    "REQUEST": "GetFeature",
                    "TYPENAMES": LAYER,
                    "OUTPUTFORMAT": "application/json",
                    "SRSNAME": "CRS:84",
                    "BBOX": bbox,
                    "COUNT": PAGE,
                    "STARTINDEX": start,
                    "SORTBY": "cleabs",
                },
            )
            r.raise_for_status()
            d = r.json()
            matched = d.get("numberMatched", matched)
            feats = d.get("features", [])
            if feats:
                frames.append(_to_gdf(feats))
            start += len(feats)
            if progress and matched is not None:
                progress(start, matched)
            if not feats or (matched is not None and start >= matched):
                break
    if not frames:
        return gpd.GeoDataFrame(columns=[*KEEP, "geometry"], geometry="geometry", crs=CRS_METRIC)
    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=CRS_METRIC)
    gdf = gdf[gdf.intersects(boundary.geometry.iloc[0])].reset_index(drop=True)
    gdf["area_m2"] = gdf.geometry.area.round(1)
    return gdf


def _to_gdf(features: list[dict]) -> gpd.GeoDataFrame:
    rows = []
    geoms = []
    for f in features:
        p = f["properties"]
        rows.append({k: p.get(k) for k in KEEP})
        # Drop Z: shapely keeps 3D coords, GeoPackage writing is simpler in 2D.
        geoms.append(shape(f["geometry"]))
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=CRS_WGS84)
    gdf["geometry"] = gdf.geometry.force_2d()
    return gdf.to_crs(CRS_METRIC)
