"""Command-line entry point."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from .ingest import ingest_commune
from .sources.communes import search_communes
from .store import CommuneStore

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


def _print_summary(store: CommuneStore) -> None:
    t = Table(title=f"Store {store.insee}", show_header=True)
    t.add_column("layer")
    t.add_column("rows", justify="right")
    for k, v in store.summary().items():
        t.add_row(k, f"{v:,}")
    console.print(t)
    console.print(f"[dim]{store.gpkg}[/dim]")
