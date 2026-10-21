"""Search + candidate attributes + scoring, with a Markdown report."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyproj
import shapely

from . import candidate_attrs
from .attributes import HouseAttributes
from .candidates import SearchQuery, search
from .config import CRS_WGS84
from .scoring import DEFAULT_WEIGHTS, Landmark, Score, add_landmark, score
from .store import CommuneStore

_from_wgs84 = pyproj.Transformer.from_crs(CRS_WGS84, "EPSG:2154", always_xy=True)


def rank(
    store: CommuneStore,
    query: SearchQuery,
    photo: HouseAttributes,
    weights: dict[str, float] | None = None,
    *,
    use_imagery: bool = True,
    landmarks: list[Landmark] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[gpd.GeoDataFrame, list[Score]]:
    """Candidates sorted by score, with the per-field detail for each row."""
    cands = search(store, query)
    if len(cands) == 0:
        return cands, []
    attrs = candidate_attrs.compute(store, cands, use_imagery=use_imagery, progress=progress)
    scores = [score(photo, a, weights) for a in attrs]
    total_w = sum((weights or DEFAULT_WEIGHTS).values())
    for lm in landmarks or []:
        x, y = _from_wgs84.transform(lm.lon, lm.lat)
        dists = shapely.distance(cands.geometry.values, shapely.Point(x, y))
        scores = [
            add_landmark(sc, lm, float(d), total_w) for sc, d in zip(scores, dists, strict=True)
        ]
    cands = cands.copy()
    cands["score"] = [s.total for s in scores]
    cands["coverage"] = [s.coverage for s in scores]
    for col in (
        "building_type",
        "storeys",
        "roof_material",
        "footprint_shape",
        "frontage_m",
        "pool",
        "roof_colour",
        "garden",
        "trees",
    ):
        cands[f"c_{col}"] = [getattr(a, col) for a in attrs]
    order = cands.sort_values(["score", "coverage"], ascending=False).index
    cands = cands.loc[order].reset_index(drop=True)
    cands["rank"] = range(1, len(cands) + 1)
    scores = [scores[i] for i in order]
    return cands, scores


def write_report(
    path: Path,
    insee: str,
    query: SearchQuery,
    photo: HouseAttributes,
    cands: gpd.GeoDataFrame,
    scores: list[Score],
    limit: int = 20,
) -> None:
    lines = [f"# Candidates for commune {insee}", ""]
    lo, hi = query.bounds
    stages = ", ".join(cands["stage"].unique()) if len(cands) else "none"
    plot = (
        "no plot filter"
        if query.plot_area is None
        else f"Plot {query.plot_area:.0f} m² (range {lo:.0f}–{hi:.0f})"
    )
    lines.append(f"{plot}, {len(cands)} candidates, stages: {stages}.")
    lines.append("")
    lines.append("## Photo attributes")
    lines.append("")
    for k, v in photo.model_dump().items():
        if k in ("confidence", "notes") or v in (None, "unknown", [], ""):
            continue
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Ranking")
    lines.append("")
    wgs = cands.to_crs(CRS_WGS84) if len(cands) else cands
    for (_, r), s in list(zip(wgs.iterrows(), scores, strict=True))[:limit]:
        pt = r.geometry.centroid
        lines.append(
            f"### #{r['rank']} {r['candidate_id']} — score {s.total:.2f} "
            f"(coverage {s.coverage:.0%}), {r['plot_area']:.0f} m², {r['stage']}"
        )
        lines.append("")
        lines.append(f"Parcels: {r['parcel_ids']}")
        lines.append(
            f"[Géoportail](https://www.geoportail.gouv.fr/carte?c={pt.x:.6f},{pt.y:.6f}&z=19"
            f"&l0=ORTHOIMAGERY.ORTHOPHOTOS::GEOPORTAIL:OGC:WMTS(1)&permalink=yes) · "
            f"[Google satellite](https://www.google.com/maps/@{pt.y:.6f},{pt.x:.6f},19z/data=!3m1!1e3)"
        )
        lines.append("")
        lines.append("| field | photo | candidate | similarity | weight |")
        lines.append("| --- | --- | --- | --- | --- |")
        for f in s.fields:
            lines.append(
                f"| {f.field} | {f.photo} | {f.candidate} | {f.similarity:.2f} | {f.weight:.1f} |"
            )
        lines.append("")
    lines.append("## Weights")
    lines.append("")
    lines.append(", ".join(f"{k}={v}" for k, v in DEFAULT_WEIGHTS.items()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def export(cands: gpd.GeoDataFrame, path: Path) -> None:
    out = cands.to_crs(CRS_WGS84)
    for col in out.columns:
        if out[col].dtype == object and col != "geometry":
            out[col] = out[col].map(lambda v: None if v is None or v != v else v)
    pd.set_option("future.no_silent_downcasting", True)
    out.to_file(path, driver="GeoJSON")
