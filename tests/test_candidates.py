"""Synthetic commune: a 4x3 grid of 20x20 m parcels (400 m² each), one with a house."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from house_locator import grouping
from house_locator.candidates import SearchQuery, search_groups, search_single


def grid(cols=4, rows=3, size=20.0) -> gpd.GeoDataFrame:
    rows_ = []
    for r in range(rows):
        for c in range(cols):
            rows_.append(
                {
                    "id": f"P{r}{c}",
                    "geometry": box(c * size, r * size, (c + 1) * size, (r + 1) * size),
                }
            )
    g = gpd.GeoDataFrame(rows_, crs="EPSG:2154")
    g["plot_area"] = g.geometry.area
    for col in ("n_buildings", "building_area", "building_max_area", "n_light", "topo_n"):
        g[col] = 0.0
    g["topo_etages_max"] = np.nan
    g["topo_hauteur_max"] = np.nan
    g["topo_residentiel"] = False
    return g


def with_house(g: gpd.GeoDataFrame, pid: str, area=90.0) -> gpd.GeoDataFrame:
    g = g.copy()
    m = g["id"] == pid
    g.loc[m, ["n_buildings", "building_area", "building_max_area"]] = [1, area, area]
    return g


def test_adjacency_shares_edges_not_corners():
    g = grid()
    nbrs = grouping.adjacency(g)
    idx = {pid: i for i, pid in enumerate(g["id"])}
    # P00 (corner) touches P01 and P10 by an edge, P11 only by a corner.
    assert set(nbrs[idx["P00"]]) == {idx["P01"], idx["P10"]}
    # P11 (interior) has 4 edge-neighbours.
    assert len(nbrs[idx["P11"]]) == 4


def test_single_search_matches_area_and_requires_building():
    g = with_house(grid(), "P11")
    q = SearchQuery(plot_area=420, tolerance=0.1)
    lo, hi = q.bounds
    res = search_single(g, q, lo, hi, stage="single")
    assert list(res["parcel_ids"]) == ["P11"]
    assert res.iloc[0]["area_delta_pct"] == pytest.approx(-4.8, abs=0.1)

    # Out of range: nothing.
    q2 = SearchQuery(plot_area=1000, tolerance=0.1)
    assert len(search_single(g, q2, *q2.bounds, stage="single")) == 0


def test_groups_of_two_contain_the_house_parcel():
    g = with_house(grid(), "P11")
    q = SearchQuery(plot_area=800, tolerance=0.05)
    lo, hi = q.bounds
    res = search_groups(g, q, lo, hi, 2, [], stage="group2")
    # P11 has 4 edge neighbours -> 4 pairs, each 800 m².
    assert len(res) == 4
    assert all("P11" in p for p in res["parcel_ids"])
    assert set(res["plot_area"]) == {800.0}
    assert res.geometry.geom_type.eq("Polygon").all()  # unions are contiguous


def test_groups_of_three_dedup_and_dvf_flag():
    g = with_house(grid(), "P11")
    q = SearchQuery(plot_area=1200, tolerance=0.05)
    lo, hi = q.bounds
    dvf_groups = [frozenset({"P10", "P11", "P12"})]
    res = search_groups(g, q, lo, hi, 3, dvf_groups, stage="group3")
    assert res["parcel_ids"].is_unique
    assert all(len(p.split(",")) == 3 for p in res["parcel_ids"])
    flagged = res[res["dvf_grouped"]]
    assert list(flagged["parcel_ids"]) == ["P10,P11,P12"]


def test_dvf_parcel_groups_only_multi_parcel_mutations():
    dvf = pd.DataFrame(
        {
            "id_mutation": ["m1", "m1", "m1", "m2", "m3", "m3"],
            "id_parcelle": ["A", "B", "B", "C", "D", None],
        }
    )
    groups = grouping.dvf_parcel_groups(dvf)
    assert groups == [frozenset({"A", "B"})]
