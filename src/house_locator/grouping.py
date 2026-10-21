"""Optional fallback: group adjacent parcels so their summed area matches the target.

Many French properties span several cadastral parcels. This module enumerates connected
sets of up to `max_parcels` parcels whose summed plot area falls in [lo, hi]. It is
deliberately separate from the default single-parcel search and only runs on demand.
"""

from __future__ import annotations

from collections.abc import Iterator

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

MIN_SHARED_EDGE_M = 2.0  # parcels touching by less than this are not neighbours


def adjacency(parcels: gpd.GeoDataFrame) -> dict[int, list[int]]:
    """Neighbour lists keyed by positional index. Two parcels are adjacent when they share
    a boundary longer than MIN_SHARED_EDGE_M (a shared corner does not count)."""
    geoms = parcels.geometry.values
    tree = shapely.STRtree(geoms)
    a, b = tree.query(geoms, predicate="intersects")
    mask = a < b
    a, b = a[mask], b[mask]
    shared = shapely.length(shapely.intersection(geoms[a], geoms[b]))
    keep = shared >= MIN_SHARED_EDGE_M
    nbrs: dict[int, list[int]] = {i: [] for i in range(len(parcels))}
    for i, j in zip(a[keep], b[keep], strict=True):
        nbrs[int(i)].append(int(j))
        nbrs[int(j)].append(int(i))
    return nbrs


def connected_groups(
    nbrs: dict[int, list[int]],
    areas: np.ndarray,
    seeds: np.ndarray,
    lo: float,
    hi: float,
    max_parcels: int,
) -> Iterator[frozenset[int]]:
    """Yield connected parcel sets of size 2..max_parcels, containing at least one seed,
    with summed area in [lo, hi]. Each set is yielded once."""
    seen: set[frozenset[int]] = set()
    seed_set = set(int(s) for s in seeds)

    def extend(group: set[int], frontier: set[int], total: float) -> Iterator[frozenset[int]]:
        for n in sorted(frontier):
            t = total + areas[n]
            if t > hi:
                continue
            g = group | {n}
            key = frozenset(g)
            if key in seen:
                continue
            seen.add(key)
            if lo <= t <= hi and g & seed_set:
                yield key
            if len(g) < max_parcels:
                new_frontier = (frontier | set(nbrs[n])) - g
                yield from extend(g, new_frontier, t)

    for s in sorted(seed_set):
        if areas[s] > hi:
            continue
        yield from extend({s}, set(nbrs[s]), float(areas[s]))


def dvf_parcel_groups(dvf: pd.DataFrame) -> list[frozenset[str]]:
    """Sets of parcel ids that were sold together in one mutation (a strong hint that they
    form one property). Only multi-parcel mutations are returned."""
    if dvf.empty:
        return []
    g = dvf.dropna(subset=["id_parcelle"]).groupby("id_mutation")["id_parcelle"].agg(set)
    return [frozenset(s) for s in g if len(s) > 1]
