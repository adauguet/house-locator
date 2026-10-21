"""Command-line entry point."""

from __future__ import annotations

from pathlib import Path

import typer
from PIL import Image
from rich.console import Console
from rich.table import Table

from .attributes import HouseAttributes
from .candidates import SearchQuery
from .candidates import search as run_search
from .config import CRS_WGS84
from .describe import describe_photos, load_facts
from .ingest import ingest_commune
from .rank import export, write_report
from .rank import rank as run_rank
from .scoring import Landmark
from .sources.communes import search_communes
from .store import CommuneStore
from .vlm import get_vlm

app = typer.Typer(no_args_is_help=True, help="Locate a house from photos and open French geodata.")
console = Console()


@app.command()
def ingest(
    insee: list[str] = typer.Argument(..., help="INSEE commune code(s), e.g. 26027"),
    force: bool = typer.Option(False, help="Re-download and rebuild even if the store exists"),
    skip_bdtopo: bool = typer.Option(False, help="Skip the BD TOPO WFS fetch (slow on big cities)"),
    skip_dvf: bool = typer.Option(False, help="Skip DVF sales download"),
) -> None:
    """Download and build the local store for one or more communes."""
    for code in insee:
        store = ingest_commune(
            code,
            force=force,
            skip_bdtopo=skip_bdtopo,
            skip_dvf=skip_dvf,
            log=lambda m: console.print(f"[dim]{m}[/dim]"),
        )
        _print_summary(store)


@app.command()
def info(insee: str = typer.Argument(..., help="INSEE commune code")) -> None:
    """Show what is in the local store for a commune."""
    store = CommuneStore(insee)
    if not store.exists():
        console.print(f"[red]No store for {insee}. Run: house-locator ingest {insee}[/red]")
        raise typer.Exit(1)
    _print_summary(store)


@app.command()
def communes(name: str = typer.Argument(..., help="Commune name to search")) -> None:
    """Look up INSEE codes by commune name."""
    t = Table("INSEE", "Nom", "Dept", "Population", "Surface (ha)")
    for c in search_communes(name):
        t.add_row(c.code, c.nom, c.departement, str(c.population or ""), f"{c.surface_ha or 0:.0f}")
    console.print(t)


@app.command()
def search(
    insee: str = typer.Argument(..., help="INSEE commune code (must be ingested)"),
    plot: float = typer.Option(..., "--plot", help="Approximate plot area in m²"),
    tol: float = typer.Option(0.2, help="Relative tolerance on plot area (0.2 = ±20%)"),
    min_building: float = typer.Option(30.0, help="Minimum hard-building footprint in m²"),
    group: str = typer.Option(
        "auto", help="Adjacent-parcel grouping: auto (fallback when empty), never, always"
    ),
    max_parcels: int = typer.Option(3, help="Max parcels per group"),
    out: Path | None = typer.Option(None, help="Write candidates as GeoJSON (WGS84)"),
    limit: int = typer.Option(30, help="Rows to print"),
) -> None:
    """Find candidate properties matching an approximate plot area."""
    store = CommuneStore(insee)
    if not store.exists():
        console.print(f"[red]No store for {insee}. Run: house-locator ingest {insee}[/red]")
        raise typer.Exit(1)
    if group not in ("auto", "never", "always"):
        raise typer.BadParameter("group must be auto, never or always")
    q = SearchQuery(
        plot_area=plot,
        tolerance=tol,
        min_building_area=min_building,
        group=group,  # type: ignore[arg-type]
        max_parcels=max_parcels,
    )
    cands = run_search(store, q)
    lo, hi = q.bounds
    console.print(
        f"[dim]{len(cands)} candidates for {plot:.0f} m² (range {lo:.0f}–{hi:.0f}), "
        f"stages: {', '.join(cands['stage'].unique()) or 'none'}[/dim]"
    )
    t = Table("id", "plot m²", "Δ%", "bldg", "bldg m²", "max m²", "fl", "h", "stage", "parcels")
    for _, r in cands.head(limit).iterrows():
        t.add_row(
            r["candidate_id"],
            f"{r['plot_area']:.0f}",
            f"{r['area_delta_pct']:+.0f}",
            str(int(r["n_buildings"])),
            f"{r['building_area']:.0f}",
            f"{r['building_max_area']:.0f}",
            _fmt(r["topo_etages_max"], ".0f"),
            _fmt(r["topo_hauteur_max"], ".1f"),
            r["stage"],
            r["parcel_ids"],
        )
    console.print(t)
    if out is not None:
        cands.to_crs(CRS_WGS84).to_file(out, driver="GeoJSON")
        console.print(f"[dim]wrote {out}[/dim]")


@app.command()
def describe(
    photos: list[Path] = typer.Argument(..., help="Photos of the house (jpg/png/heic)"),
    out: Path | None = typer.Option(None, help="Write attributes JSON here"),
    facts: Path | None = typer.Option(None, help="JSON of known facts that override the model"),
    model: str | None = typer.Option(None, help="VLM spec, e.g. ollama:qwen3-vl:8b"),
) -> None:
    """Extract house attributes from photos with a local vision model."""
    vlm = get_vlm(model)
    console.print(f"[dim]{len(photos)} photo(s) -> {vlm.name}[/dim]")
    attrs = describe_photos(photos, vlm, load_facts(facts))
    text = attrs.model_dump_json(indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        console.print(f"[dim]wrote {out}[/dim]")
    console.print_json(text)


@app.command()
def rank(
    insee: str = typer.Argument(..., help="INSEE commune code (must be ingested)"),
    attributes: Path = typer.Option(..., "--attributes", "-a", help="JSON from `describe`"),
    plot: float | None = typer.Option(
        None, "--plot", help="Approximate plot area in m² (omit: no filter)"
    ),
    tol: float = typer.Option(0.2, help="Relative tolerance on plot area"),
    min_building: float = typer.Option(30.0, help="Minimum hard-building footprint in m²"),
    group: str = typer.Option("auto", help="Adjacent-parcel grouping: auto, never, always"),
    max_parcels: int = typer.Option(3, help="Max parcels per group"),
    out: Path | None = typer.Option(None, help="Ranked candidates as GeoJSON (WGS84)"),
    report: Path | None = typer.Option(None, help="Markdown report with per-field scores"),
    limit: int = typer.Option(20, help="Rows to print / include in the report"),
    imagery: bool = typer.Option(True, help="Fetch BD ORTHO crops for pool/roof/garden"),
    near: list[str] = typer.Option(
        [], help="Landmark the house is near: 'lat,lon[,radius_m]' (repeatable)"
    ),
) -> None:
    """Score and rank candidates against photo attributes."""
    store = CommuneStore(insee)
    if not store.exists():
        console.print(f"[red]No store for {insee}. Run: house-locator ingest {insee}[/red]")
        raise typer.Exit(1)
    if group not in ("auto", "never", "always"):
        raise typer.BadParameter("group must be auto, never or always")
    photo = HouseAttributes.model_validate_json(attributes.read_text())
    q = SearchQuery(
        plot_area=plot,
        tolerance=tol,
        min_building_area=min_building,
        group=group,  # type: ignore[arg-type]
        max_parcels=max_parcels,
    )
    landmarks = []
    for spec in near:
        parts = [float(x) for x in spec.split(",")]
        if len(parts) not in (2, 3):
            raise typer.BadParameter("--near expects lat,lon[,radius_m]")
        landmarks.append(Landmark(parts[0], parts[1], *parts[2:]))
    with console.status("scoring...") as status:
        cands, scores = run_rank(
            store,
            q,
            photo,
            use_imagery=imagery,
            landmarks=landmarks,
            progress=lambda i, n: status.update(f"imagery {i}/{n}"),
        )
    console.print(f"[dim]{len(cands)} candidates scored[/dim]")
    cols = ["#", "id", "score", "cov", "m²", "type", "fl", "roof", "shape", "front"]
    cols += ["pool", "colour", "garden", "trees", "parcels"]
    t = Table(*cols)
    for (_, r), s in list(zip(cands.iterrows(), scores, strict=True))[:limit]:
        t.add_row(
            str(r["rank"]),
            r["candidate_id"],
            f"{s.total:.2f}",
            f"{s.coverage:.0%}",
            f"{r['plot_area']:.0f}",
            _str(r["c_building_type"]),
            _fmt(r["c_storeys"], ".0f"),
            _str(r["c_roof_material"]),
            _str(r["c_footprint_shape"]),
            _fmt(r["c_frontage_m"], ".0f"),
            "" if r["c_pool"] is None else ("yes" if r["c_pool"] else "no"),
            _str(r["c_roof_colour"]),
            _str(r["c_garden"]),
            _str(r["c_trees"]),
            r["parcel_ids"],
        )
    console.print(t)
    if out is not None:
        export(cands, out)
        console.print(f"[dim]wrote {out}[/dim]")
    if report is not None:
        write_report(report, insee, q, photo, cands, scores, limit)
        console.print(f"[dim]wrote {report}[/dim]")


@app.command()
def crops(
    insee: str = typer.Argument(..., help="INSEE commune code"),
    parcel: list[str] = typer.Argument(..., help="Parcel id(s); join a group with commas"),
    out: Path = typer.Option(Path("crops"), help="Directory for the PNGs"),
) -> None:
    """Debug: save the BD ORTHO crop of given parcels with masks and the imagery features."""
    import geopandas as gpd

    from . import candidate_attrs, imagery
    from .debug import save_crop

    store = CommuneStore(insee)
    parcels = store.read_layer("parcelles").set_index("id")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in parcel:
        ids = pid.split(",")
        geom = parcels.loc[ids].geometry.union_all()
        rows.append({"parcel_ids": pid, "geometry": geom})
    cands = gpd.GeoDataFrame(rows, geometry="geometry", crs=parcels.crs)
    attrs = candidate_attrs.compute(store, cands, use_imagery=True)
    for (_, c), a in zip(cands.iterrows(), attrs, strict=True):
        path = out / f"{c['parcel_ids'].replace(',', '+')}.png"
        save_crop(store, c.geometry, c["parcel_ids"], path)
        console.print(f"{c['parcel_ids']}: {a.model_dump_json(exclude_none=True)}")
        console.print(f"[dim]{path}[/dim]")
    del imagery


@app.command()
def sketch(
    plan: Path = typer.Argument(..., help="Roof plan JSON (see sketch.RoofPlan)"),
    out: Path = typer.Option(Path("sketch.png"), help="Output PNG"),
    m_per_px: float = typer.Option(0.07, help="Ground resolution of the rendering"),
    rotation: float = typer.Option(0.0, help="Ridge rotation, degrees clockwise from east"),
) -> None:
    """Render the top-down roof-plan sketch described in a JSON file."""
    from .sketch import RoofPlan, render

    rp = RoofPlan.model_validate_json(plan.read_text())
    img = render(rp, m_per_px, rotation)
    bg = Image.new("RGBA", img.size, (30, 30, 30, 255))
    bg.alpha_composite(img)
    bg.convert("RGB").save(out)
    console.print(f"[dim]wrote {out}[/dim]")


@app.command()
def compare(
    insee: str = typer.Argument(..., help="INSEE commune code"),
    plan: Path = typer.Option(..., "--plan", help="Roof plan JSON"),
    parcel: list[str] = typer.Option([], "--parcel", help="Parcel id(s); repeatable"),
    ranked: Path | None = typer.Option(None, help="Ranked GeoJSON from `rank`"),
    top: int = typer.Option(20, help="How many of the ranked candidates to sheet"),
    out: Path = typer.Option(Path("compare"), help="Output directory"),
) -> None:
    """Contact sheets: candidate orthophoto beside the sketch rotated to the building axis."""
    import geopandas as gpd

    from .compare import sheet
    from .sketch import RoofPlan

    rp = RoofPlan.model_validate_json(plan.read_text())
    store = CommuneStore(insee)
    ids = list(parcel)
    if ranked is not None:
        g = gpd.read_file(ranked)
        ids += [p for p in g["parcel_ids"].head(top) if p not in ids]
    for i, pid in enumerate(ids, 1):
        path = sheet(store, pid, rp, out / f"{i:02d}_{pid.replace(',', '+')}.png")
        console.print(f"[dim]{path}[/dim]")


@app.command()
def scan(
    insee: str = typer.Argument(..., help="INSEE commune code"),
    out: Path = typer.Option(Path("scan"), help="Output directory"),
    plot_min: float = typer.Option(0, help="Min plot area m²"),
    plot_max: float = typer.Option(1e9, help="Max plot area m²"),
    long_min: float = typer.Option(0, help="Main building: min long side m"),
    long_max: float = typer.Option(1e9, help="Main building: max long side m"),
    short_min: float = typer.Option(0, help="Main building: min short side m"),
    short_max: float = typer.Option(1e9, help="Main building: max short side m"),
    area_min: float = typer.Option(0, help="Main building: min footprint m²"),
    area_max: float = typer.Option(1e9, help="Main building: max footprint m²"),
    window: float = typer.Option(44.0, help="Thumbnail window in metres"),
) -> None:
    """Thumbnail grids of every built parcel passing simple geometric filters."""
    import math

    import shapely

    from .mosaic import mosaic
    from .parcels import assign_to_parcels

    store = CommuneStore(insee)
    parcels = store.read_layer("parcelles")
    cad = store.read_layer("batiments_cadastre")
    cad = cad[cad["type"] == "01"].reset_index(drop=True)
    cad["parcel_id"] = assign_to_parcels(parcels[["id", "geometry"]], cad)["parcel_id"].reindex(
        cad.index
    )
    main = (
        cad.sort_values("area_m2", ascending=False)
        .drop_duplicates("parcel_id")
        .set_index("parcel_id")
    )
    items = []
    for _, r in parcels.iterrows():
        pid = r["id"]
        if pid not in main.index:
            continue
        plot_area = r["contenance"] if r["contenance"] and r["contenance"] > 0 else r.geometry.area
        if not (plot_min <= plot_area <= plot_max):
            continue
        g = main.loc[pid].geometry
        if not (area_min <= g.area <= area_max):
            continue
        rect = shapely.minimum_rotated_rectangle(g)
        xs, ys = rect.exterior.coords.xy
        a = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
        b = math.hypot(xs[2] - xs[1], ys[2] - ys[1])
        lo, hi = min(a, b), max(a, b)
        if not (long_min <= hi <= long_max and short_min <= lo <= short_max):
            continue
        items.append((f"{pid[-6:]} {plot_area:.0f}m2 {hi:.0f}x{lo:.0f}", r.geometry, g))
    console.print(f"[dim]{len(items)} parcels pass the filters[/dim]")
    for p in mosaic(items, out, window_m=window):
        console.print(f"[dim]{p}[/dim]")


def _fmt(v: float | None, spec: str) -> str:
    return "" if v is None or v != v else format(v, spec)  # None/NaN-safe


def _str(v: object) -> str:
    return "" if v is None or v != v else str(v)


def _print_summary(store: CommuneStore) -> None:
    t = Table(title=f"Store {store.insee}", show_header=True)
    t.add_column("layer")
    t.add_column("rows", justify="right")
    for k, v in store.summary().items():
        t.add_row(k, f"{v:,}")
    console.print(t)
    console.print(f"[dim]{store.gpkg}[/dim]")
