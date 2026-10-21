"""Per-commune on-disk store: a GeoPackage for spatial layers, Parquet for DVF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from .config import dvf_path, store_path

LAYERS = ("commune", "parcelles", "batiments_cadastre", "batiments_bdtopo")


@dataclass
class CommuneStore:
    insee: str

    @property
    def gpkg(self) -> Path:
        return store_path(self.insee)

    @property
    def dvf(self) -> Path:
        return dvf_path(self.insee)

    @property
    def _building(self) -> Path:
        return self.gpkg.with_suffix(".building.gpkg")

    def exists(self) -> bool:
        return self.gpkg.exists()

    def begin(self) -> None:
        """Start a fresh build. Layers are written to a temp file until `commit()`."""
        self._building.unlink(missing_ok=True)

    def commit(self) -> None:
        """Atomically publish the build: a store either has every layer or does not exist."""
        self._building.replace(self.gpkg)

    def write_layer(self, name: str, gdf: gpd.GeoDataFrame) -> None:
        gdf = gdf.copy()
        # GeoPackage has no bool type; pyogrio maps it, but be explicit to avoid surprises.
        for col in gdf.columns:
            if col != "geometry" and gdf[col].dtype == bool:
                gdf[col] = gdf[col].astype("int16")
        gdf.to_file(self._building, layer=name, driver="GPKG", engine="pyogrio")

    def read_layer(self, name: str, **kwargs) -> gpd.GeoDataFrame:
        return gpd.read_file(self.gpkg, layer=name, engine="pyogrio", **kwargs)

    def layers(self) -> list[str]:
        if not self.gpkg.exists():
            return []
        return [name for name, _ in pyogrio.list_layers(self.gpkg)]

    def write_dvf(self, df: pd.DataFrame) -> None:
        df.to_parquet(self.dvf, index=False)

    def read_dvf(self) -> pd.DataFrame:
        return pd.read_parquet(self.dvf)

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name in self.layers():
            out[name] = pyogrio.read_info(self.gpkg, layer=name)["features"]
        if self.dvf.exists():
            out["dvf_rows"] = len(pd.read_parquet(self.dvf, columns=["id_mutation"]))
        return out
