"""Commune metadata and boundary from geo.api.gouv.fr."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
from shapely.geometry import shape

from ..config import CRS_METRIC, CRS_WGS84
from ..http import client

BASE = "https://geo.api.gouv.fr/communes"


@dataclass(frozen=True)
class Commune:
    code: str
    nom: str
    departement: str
    population: int | None
    surface_ha: float | None


def fetch_commune(insee: str) -> tuple[Commune, gpd.GeoDataFrame]:
    """Return commune metadata and a one-row GeoDataFrame with its boundary (Lambert-93)."""
    with client() as c:
        r = c.get(
            f"{BASE}/{insee}",
            params={"fields": "nom,code,codeDepartement,population,surface,contour"},
        )
        r.raise_for_status()
    d = r.json()
    meta = Commune(
        code=d["code"],
        nom=d["nom"],
        departement=d["codeDepartement"],
        population=d.get("population"),
        surface_ha=d.get("surface"),
    )
    gdf = gpd.GeoDataFrame(
        {"code": [meta.code], "nom": [meta.nom], "departement": [meta.departement]},
        geometry=[shape(d["contour"])],
        crs=CRS_WGS84,
    ).to_crs(CRS_METRIC)
    return meta, gdf


def search_communes(name: str, limit: int = 10) -> list[Commune]:
    with client() as c:
        r = c.get(
            BASE,
            params={
                "nom": name,
                "fields": "nom,code,codeDepartement,population,surface",
                "limit": limit,
            },
        )
        r.raise_for_status()
    return [
        Commune(
            code=d["code"],
            nom=d["nom"],
            departement=d["codeDepartement"],
            population=d.get("population"),
            surface_ha=d.get("surface"),
        )
        for d in r.json()
    ]
