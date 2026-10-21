"""Phase 2: candidate properties from an approximate plot area.

Default path: single parcels whose plot area is within tolerance and which carry a building.
Fallback (opt-in or automatic on empty results): adjacent-parcel groups, see `grouping`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import grouping
from .parcels import enrich_parcels
from .store import CommuneStore

GroupMode = Literal["auto", "never", "always"]


@dataclass(frozen=True)
class SearchQuery:
    plot_area: float | None  # None = no area filter (every built parcel is a candidate)
    tolerance: float = 0.2  # fraction of plot_area
    min_building_area: float = 30.0  # m² of hard building required on the property
    group: GroupMode = "auto"
    max_parcels: int = 3
    widen: bool = True  # in auto mode, retry single parcels at double tolerance first

    @property
    def bounds(self) -> tuple[float, float]:
        if self.plot_area is None:
            return 0.0, float("inf")
        return self.plot_area * (1 - self.tolerance), self.plot_area * (1 + self.tolerance)


CANDIDATE_COLS = [
    "candidate_id",
    "parcel_ids",
    "n_parcels",
    "plot_area",
    "area_delta_pct",
    "n_buildings",
    "building_area",
    "building_max_area",
    "n_light",
    "topo_etages_max",
    "topo_hauteur_max",
    "topo_residentiel",
    "dvf_grouped",
    "stage",
    "geometry",
]


def search(store: CommuneStore, query: SearchQuery) -> gpd.GeoDataFrame:
    """Run the search with escalation and return candidates sorted by area closeness."""
    parcels = enrich_parcels(store)
    dvf_groups = grouping.dvf_parcel_groups(store.read_dvf()) if store.dvf.exists() else []

    stages: list[gpd.GeoDataFrame] = []
    lo, hi = query.bounds
    stages.append(search_single(parcels, query, lo, hi, stage="single"))

    def empty() -> bool:
        return sum(len(s) for s in stages) == 0

    if query.plot_area is None:
        # Without a target area, widening and grouping are meaningless.
        return _finish(stages, parcels)

    if query.group == "auto" and empty() and query.widen:
        wlo, whi = (
            query.plot_area * (1 - 2 * query.tolerance),
            query.plot_area * (1 + 2 * query.tolerance),
        )
        stages.append(search_single(parcels, query, wlo, whi, stage="single_wide"))

    if query.group == "always" or (query.group == "auto" and empty()):
        for k in range(2, query.max_parcels + 1):
            stages.append(search_groups(parcels, query, lo, hi, k, dvf_groups, stage=f"group{k}"))
            if query.group == "auto" and not empty():
                break

    return _finish(stages, parcels)


def _finish(stages: list[gpd.GeoDataFrame], parcels: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = pd.concat([s for s in stages if len(s)], ignore_index=True) if stages else None
    if out is None or len(out) == 0:
        return gpd.GeoDataFrame(columns=CANDIDATE_COLS, geometry="geometry", crs=parcels.crs)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=parcels.crs)
    out = out.sort_values(["n_parcels", "area_delta_pct"], key=_sort_key).reset_index(drop=True)
    out["candidate_id"] = [f"c{i + 1:04d}" for i in range(len(out))]
    return out[CANDIDATE_COLS]


def _sort_key(s: pd.Series) -> pd.Series:
    return s.abs() if s.name == "area_delta_pct" else s


def search_single(
    parcels: gpd.GeoDataFrame, query: SearchQuery, lo: float, hi: float, *, stage: str
) -> gpd.GeoDataFrame:
    m = parcels["plot_area"].between(lo, hi) & (
        parcels["building_max_area"] >= query.min_building_area
    )
    sel = parcels[m].copy()
    sel["candidate_id"] = ""
    sel["parcel_ids"] = sel["id"]
    sel["n_parcels"] = 1
    sel["area_delta_pct"] = _delta_pct(sel["plot_area"], query.plot_area)
    sel["dvf_grouped"] = False
    sel["stage"] = stage
    return sel[CANDIDATE_COLS]


def search_groups(
    parcels: gpd.GeoDataFrame,
    query: SearchQuery,
    lo: float,
    hi: float,
    size: int,
    dvf_groups: list[frozenset[str]],
    *,
    stage: str,
) -> gpd.GeoDataFrame:
    """Connected groups of exactly `size` parcels with summed area in [lo, hi]. Groups must
    contain a parcel carrying a building (the seed); other members may be bare land."""
    # Only parcels small enough to be part of a group of this size matter.
    pool = parcels[parcels["plot_area"] <= hi].reset_index(drop=True)
    if len(pool) < size:
        return gpd.GeoDataFrame(columns=CANDIDATE_COLS, geometry="geometry", crs=parcels.crs)
    nbrs = grouping.adjacency(pool)
    areas = pool["plot_area"].to_numpy(dtype=float)
    seeds = np.flatnonzero(pool["building_max_area"].to_numpy() >= query.min_building_area)
    rows = []
    ids = pool["id"].to_numpy()
    for g in grouping.connected_groups(nbrs, areas, seeds, lo, hi, size):
        if len(g) != size:
            continue
        idx = sorted(g)
        members = pool.iloc[idx]
        pid = frozenset(ids[idx])
        rows.append(
            {
                "candidate_id": "",
                "parcel_ids": ",".join(sorted(pid)),
                "n_parcels": size,
                "plot_area": float(areas[idx].sum()),
                "n_buildings": int(members["n_buildings"].sum()),
                "building_area": float(members["building_area"].sum()),
                "building_max_area": float(members["building_max_area"].max()),
                "n_light": int(members["n_light"].sum()),
                "topo_etages_max": members["topo_etages_max"].max(),
                "topo_hauteur_max": members["topo_hauteur_max"].max(),
                "topo_residentiel": bool(members["topo_residentiel"].any()),
                "dvf_grouped": any(pid <= d for d in dvf_groups),
                "stage": stage,
                "geometry": shapely.union_all(members.geometry.values),
            }
        )
    if not rows:
        return gpd.GeoDataFrame(columns=CANDIDATE_COLS, geometry="geometry", crs=parcels.crs)
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=parcels.crs)
    out["area_delta_pct"] = _delta_pct(out["plot_area"], query.plot_area)
    return out[CANDIDATE_COLS]


def _delta_pct(area: pd.Series, target: float | None) -> pd.Series:
    if target is None:
        return pd.Series(0.0, index=area.index)
    return ((area - target) / target * 100).round(1)
