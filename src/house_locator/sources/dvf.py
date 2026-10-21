"""DVF (Demandes de valeurs foncières): property sales with parcel ids, from geo-dvf CSVs."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from ..config import raw_dir
from ..http import download

BASE = "https://files.data.gouv.fr/geo-dvf/latest/csv"
FIRST_YEAR = 2014

KEEP = [
    "id_mutation",
    "date_mutation",
    "nature_mutation",
    "valeur_fonciere",
    "adresse_numero",
    "adresse_suffixe",
    "adresse_nom_voie",
    "code_postal",
    "code_commune",
    "id_parcelle",
    "nombre_lots",
    "type_local",
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "nature_culture",
    "surface_terrain",
    "longitude",
    "latitude",
]


def fetch_dvf(insee: str, *, force: bool = False) -> pd.DataFrame:
    """Concatenate every published year for the commune. Years not published are skipped."""
    dept = insee[:2] if not insee.startswith("97") else insee[:3]
    frames = []
    for year in range(FIRST_YEAR, dt.date.today().year + 1):
        path = download(
            f"{BASE}/{year}/communes/{dept}/{insee}.csv",
            raw_dir(insee) / f"dvf-{year}.csv",
            force=force,
        )
        if path is None:
            continue
        df = pd.read_csv(path, dtype={"code_commune": str, "code_postal": str}, low_memory=False)
        frames.append(df[[c for c in KEEP if c in df.columns]])
    if not frames:
        return pd.DataFrame(columns=KEEP)
    df = pd.concat(frames, ignore_index=True)
    df["date_mutation"] = pd.to_datetime(df["date_mutation"])
    return df
