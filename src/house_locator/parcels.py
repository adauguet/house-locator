"""Enrich cadastre parcels with building facts from the cadastre and BD TOPO layers."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from .store import CommuneStore

PARCEL_COLS = ["id", "section", "numero", "contenance", "area_m2", "geometry"]


def enrich_parcels(store: CommuneStore) -> gpd.GeoDataFrame:
    """One row per parcel with building counts/areas and BD TOPO aggregates.

    Buildings are assigned to the parcel containing their representative point.
    """
    parcels = store.read_layer("parcelles")[PARCEL_COLS].copy()
    parcels["plot_area"] = np.where(
        parcels["contenance"].fillna(0) > 0, parcels["contenance"], parcels["area_m2"]
    ).astype(float)

    cad = store.read_layer("batiments_cadastre")
    parcels = parcels.merge(_cadastre_facts(parcels, cad), on="id", how="left")

    if "batiments_bdtopo" in store.layers():
        topo = store.read_layer("batiments_bdtopo")
        parcels = parcels.merge(_bdtopo_facts(parcels, topo), on="id", how="left")
    else:
        for col in ("topo_n", "topo_etages_max", "topo_hauteur_max", "topo_residentiel"):
            parcels[col] = np.nan

    for col in ("n_buildings", "n_light", "building_area", "building_max_area", "topo_n"):
        parcels[col] = parcels[col].fillna(0)
    parcels["topo_residentiel"] = parcels["topo_residentiel"].fillna(False).astype(bool)
    return gpd.GeoDataFrame(parcels, geometry="geometry", crs=store.read_layer("commune").crs)


def assign_to_parcels(parcels: gpd.GeoDataFrame, buildings: gpd.GeoDataFrame) -> pd.DataFrame:
    pts = buildings.copy()
    pts["geometry"] = pts.geometry.representative_point()
    target = parcels[["id", "geometry"]].rename(columns={"id": "parcel_id"})
    joined = gpd.sjoin(pts, target, how="inner", predicate="within")
    return joined.drop(columns="geometry")


def _cadastre_facts(parcels: gpd.GeoDataFrame, cad: gpd.GeoDataFrame) -> pd.DataFrame:
    j = assign_to_parcels(parcels, cad)
    hard = j[j["type"] == "01"]
    light = j[j["type"] != "01"]
    out = pd.DataFrame(
        {
            "n_buildings": hard.groupby("parcel_id").size(),
            "building_area": hard.groupby("parcel_id")["area_m2"].sum(),
            "building_max_area": hard.groupby("parcel_id")["area_m2"].max(),
            "n_light": light.groupby("parcel_id").size(),
        }
    )
    return out.rename_axis("id").reset_index()


def _bdtopo_facts(parcels: gpd.GeoDataFrame, topo: gpd.GeoDataFrame) -> pd.DataFrame:
    j = assign_to_parcels(parcels, topo)
    g = j.groupby("parcel_id")
    out = pd.DataFrame(
        {
            "topo_n": g.size(),
            "topo_etages_max": g["nombre_d_etages"].max(),
            "topo_hauteur_max": g["hauteur"].max(),
            "topo_residentiel": g["usage_1"].agg(lambda s: bool((s == "Résidentiel").any())),
        }
    )
    return out.rename_axis("id").reset_index()
