# house-locator

Find the location of a house in a French commune from photos of the house, using only free open data.

The approach is a funnel: cheap filters on open geodata shrink the candidate set from the whole
commune to a few hundred parcels, then visual attributes extracted from the photos and from
aerial imagery rank them, then a verification step produces a shortlist for a human.

Scope for now: no UI, no street-level imagery, everything free and keyless.

## Data sources (all free, no API key)

| Source | What | Access |
| --- | --- | --- |
| Cadastre Etalab | parcel and building polygons, declared parcel area | per-commune GeoJSON on cadastre.data.gouv.fr |
| IGN BD TOPO | building polygons with height, floors, roof/wall material | Géoplateforme WFS, paged 5000/request |
| IGN BD ORTHO | orthophotos (20 cm, 5–15 cm in places) | Géoplateforme WMTS (phase 4) |
| DVF | property sales with parcel ids, land area, living area | geo-dvf per-commune CSVs, last 5 years |
| geo.api.gouv.fr | commune boundary and metadata | REST |

All geometries are stored in Lambert-93 (EPSG:2154) so areas and distances are in metres.

## Usage

```sh
uv sync
uv run house-locator communes Barsac        # find the INSEE code
uv run house-locator ingest 26027           # build the local store (data/communes/26027/)
uv run house-locator info 26027
```

The store is a GeoPackage with layers `commune`, `parcelles`, `batiments_cadastre`,
`batiments_bdtopo`, plus `dvf.parquet`. Raw downloads are cached under `raw/`. A build is
atomic: the store exists only once every layer is written. Set `HOUSE_LOCATOR_DATA` to move
the data directory.

## Plan

1. **Ingestion** (done): per-commune store from the sources above.
2. **Candidate search**: filter parcels on approximate plot area (tolerance), presence of a
   building, and hard constraints. Grouping of adjacent parcels to match the summed area is an
   optional fallback, used only when the single-parcel search returns nothing or scores poorly.
3. **Photo attributes**: a local vision-language model (Ollama / MLX) fills a fixed schema from
   the ground photos: storeys, roof form/colour/material, pool, garage, garden, fence, shape.
   The model is behind an interface so a paid API can replace it.
4. **Candidate attributes**: the same schema computed from BD TOPO and BD ORTHO crops with
   classical computer vision (pool colour threshold, roof colour stats, vegetation fraction).
5. **Scoring**: per-field comparison with tolerances and weights, ranked GeoJSON and a report.
6. **Verification**: contact sheets for the top candidates and a VLM comparative re-rank.
7. **Evaluation**: a benchmark of known houses to tune weights.

Later: LiDAR HD for roof geometry, oblique imagery, Panoramax, historical orthophotos.

## Development

```sh
uv run pytest                 # unit tests
uv run pytest -m network      # live checks against the public endpoints
uv run ruff check . && uv run ruff format .
```
