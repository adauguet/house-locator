"""Paths and constants shared across the package."""

from __future__ import annotations

import os
from pathlib import Path

# Lambert-93, the metric CRS used for all stored geometries.
CRS_METRIC = "EPSG:2154"
CRS_WGS84 = "EPSG:4326"

USER_AGENT = "house-locator/0.1 (+https://github.com/adauguet/house-locator)"


def data_dir() -> Path:
    """Root directory for downloaded and derived data.

    Defaults to ./data next to the project; override with HOUSE_LOCATOR_DATA.
    """
    root = Path(os.environ.get("HOUSE_LOCATOR_DATA", "data")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def commune_dir(insee: str) -> Path:
    d = data_dir() / "communes" / insee
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw_dir(insee: str) -> Path:
    d = commune_dir(insee) / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def store_path(insee: str) -> Path:
    return commune_dir(insee) / f"{insee}.gpkg"


def dvf_path(insee: str) -> Path:
    return commune_dir(insee) / "dvf.parquet"
