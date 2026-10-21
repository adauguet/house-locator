"""Live checks against the public endpoints. Run with: pytest -m network"""

import pytest

from house_locator.sources import cadastre, communes, dvf

pytestmark = pytest.mark.network

BARSAC = "26027"  # tiny commune in the Drôme, fast to download


def test_commune_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("HOUSE_LOCATOR_DATA", str(tmp_path))
    meta, gdf = communes.fetch_commune(BARSAC)
    assert meta.nom == "Barsac"
    assert gdf.crs.to_epsg() == 2154
    assert gdf.geometry.iloc[0].area > 1e6  # > 100 ha


def test_cadastre(tmp_path, monkeypatch):
    monkeypatch.setenv("HOUSE_LOCATOR_DATA", str(tmp_path))
    p = cadastre.fetch_parcelles(BARSAC)
    assert {"id", "section", "numero", "contenance", "area_m2"} <= set(p.columns)
    assert len(p) > 1000
    b = cadastre.fetch_batiments(BARSAC)
    assert len(b) > 100


def test_dvf(tmp_path, monkeypatch):
    monkeypatch.setenv("HOUSE_LOCATOR_DATA", str(tmp_path))
    df = dvf.fetch_dvf(BARSAC)
    assert "id_parcelle" in df.columns
    assert len(df) > 0
