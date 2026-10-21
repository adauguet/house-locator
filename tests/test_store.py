import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from house_locator.store import CommuneStore


def test_store_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("HOUSE_LOCATOR_DATA", str(tmp_path))
    store = CommuneStore("00000")
    assert not store.exists()

    gdf = gpd.GeoDataFrame(
        {"id": ["a", "b"], "flag": [True, False]},
        geometry=[box(0, 0, 10, 10), box(20, 20, 30, 30)],
        crs="EPSG:2154",
    )
    store.begin()
    store.write_layer("parcelles", gdf)
    store.write_dvf(pd.DataFrame({"id_mutation": ["m1", "m2", "m3"]}))
    assert not store.exists()  # not published until commit
    store.commit()

    assert store.exists()
    assert store.layers() == ["parcelles"]
    back = store.read_layer("parcelles")
    assert list(back["id"]) == ["a", "b"]
    assert back.crs.to_epsg() == 2154
    assert store.summary() == {"parcelles": 2, "dvf_rows": 3}
