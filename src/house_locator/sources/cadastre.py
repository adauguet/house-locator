"""Cadastre Etalab: parcel and building polygons, one gzipped GeoJSON per commune."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import geopandas as gpd

from ..config import CRS_METRIC, CRS_WGS84, raw_dir
from ..http import download

BASE = "https://cadastre.data.gouv.fr/data/etalab-cadastre/latest/geojson/communes"


def _url(insee: str, layer: str) -> str:
    dept = insee[:2] if not insee.startswith("97") else insee[:3]
    return f"{BASE}/{dept}/{insee}/cadastre-{insee}-{layer}.json.gz"


def _load(path: Path) -> gpd.GeoDataFrame:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    gdf = gpd.GeoDataFrame.from_features(data["features"], crs=CRS_WGS84)
    # from_features drops the top-level "id"; put it back.
    if "id" not in gdf.columns:
        ids = [feat.get("id") for feat in data["features"]]
        if any(ids):
            gdf.insert(0, "id", ids)
    return gdf.to_crs(CRS_METRIC)


def fetch_parcelles(insee: str, *, force: bool = False) -> gpd.GeoDataFrame:
    """Parcels with cadastral id, section, numero, declared area (contenance, m²)."""
    path = download(_url(insee, "parcelles"), raw_dir(insee) / "parcelles.json.gz", force=force)
    if path is None:
        raise FileNotFoundError(f"No cadastre parcels published for commune {insee}")
    gdf = _load(path)
    gdf["area_m2"] = gdf.geometry.area.round(1)
    return gdf


def fetch_batiments(insee: str, *, force: bool = False) -> gpd.GeoDataFrame:
    """Cadastre building polygons. `type` is '01' (hard) or '02' (light structure)."""
    path = download(_url(insee, "batiments"), raw_dir(insee) / "batiments.json.gz", force=force)
    if path is None:
        raise FileNotFoundError(f"No cadastre buildings published for commune {insee}")
    gdf = _load(path)
    gdf["area_m2"] = gdf.geometry.area.round(1)
    return gdf
