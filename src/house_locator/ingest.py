"""Phase 1: build the per-commune store from public sources."""

from __future__ import annotations

from collections.abc import Callable

from .sources import bdtopo, cadastre, communes, dvf
from .store import CommuneStore

Log = Callable[[str], None]


def ingest_commune(
    insee: str,
    *,
    force: bool = False,
    skip_bdtopo: bool = False,
    skip_dvf: bool = False,
    log: Log = print,
) -> CommuneStore:
    store = CommuneStore(insee)
    if store.exists() and not force:
        log(f"[{insee}] store exists, reusing (use --force to rebuild)")
        return store

    store.begin()
    meta, boundary = communes.fetch_commune(insee)
    log(f"[{insee}] {meta.nom} ({meta.departement}), {meta.surface_ha:.0f} ha")
    store.write_layer("commune", boundary)

    parcelles = cadastre.fetch_parcelles(insee, force=force)
    store.write_layer("parcelles", parcelles)
    log(f"[{insee}] parcelles: {len(parcelles)}")

    bati = cadastre.fetch_batiments(insee, force=force)
    store.write_layer("batiments_cadastre", bati)
    log(f"[{insee}] batiments (cadastre): {len(bati)}")

    if not skip_bdtopo:

        def progress(done: int, total: int) -> None:
            log(f"[{insee}] bdtopo: {done}/{total}")

        topo = bdtopo.fetch_batiments(boundary, progress=progress)
        store.write_layer("batiments_bdtopo", topo)
        log(f"[{insee}] batiments (BD TOPO): {len(topo)}")

    if not skip_dvf:
        sales = dvf.fetch_dvf(insee, force=force)
        store.write_dvf(sales)
        log(f"[{insee}] dvf rows: {len(sales)}")

    store.commit()
    return store
