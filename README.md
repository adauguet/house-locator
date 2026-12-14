# house-locator

Find the address of a house from a real-estate listing: the listing gives the commune, the photos
and often the plot area, but hides the exact address. house-locator narrows it down using only
free open data.

The approach is a funnel: cheap filters on open geodata shrink the candidate set from the whole
commune to a few hundred parcels, then visual attributes extracted from the photos and from
aerial imagery rank them, then a verification step produces a shortlist for a human.

Scope for now: no UI, no street-level imagery, everything free and keyless.

## Intended use

This is meant for house hunters who want to see where a listed property actually is (street,
neighbours, exposure) before contacting the agency. Use it on photos that were published to sell a
property, not to find where a person lives. The output is a ranked shortlist of candidate parcels,
never a certainty, and it should be checked by a human.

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
uv run house-locator search 26027 --plot 850 --tol 0.15 --out candidates.geojson
```

`search` returns parcels whose plot area is within tolerance and which carry a hard building
of at least `--min-building` m² (default 30). Columns include building counts and areas from
the cadastre and the max floor count and height from BD TOPO. Results are sorted by number of
parcels, then by closeness to the target area.

Adjacent-parcel grouping is a fallback, controlled by `--group`:

- `auto` (default): single parcels first; if none, retry at double tolerance; if still none,
  groups of 2, then 3, up to `--max-parcels`, stopping at the first stage with results.
- `never`: single parcels only.
- `always`: single parcels plus every group size, merged.

Groups are connected sets sharing at least 2 m of boundary, must contain a parcel with a
building, and are flagged `dvf_grouped` when the same parcels were sold together in a DVF
mutation. Grouping multiplies candidates (Valence, 850 m² ±10%: 584 single parcels, about
9,000 with groups of up to 3), which is why it is off by default.

The store is a GeoPackage with layers `commune`, `parcelles`, `batiments_cadastre`,
`batiments_bdtopo`, plus `dvf.parquet`. Raw downloads are cached under `raw/`. A build is
atomic: the store exists only once every layer is written. Set `HOUSE_LOCATOR_DATA` to move
the data directory.

## Photo attributes (phase 3)

```sh
brew install ollama && ollama serve &
ollama pull qwen3-vl:8b                      # ~6 GB, one-off
uv run house-locator describe photos/*.jpg --out case/attributes.json --facts facts.json
```

`describe` sends the photos to a local vision-language model and fills the `HouseAttributes`
schema (storeys, roof form/material/colour, walls, shutters, pool, garage, garden, fence,
footprint shape, frontage, visible text, landmarks, per-field confidence). It runs two passes:
a free-text surveyor description, then the JSON constrained to the schema with every field
required. `--facts` is a JSON object of known facts that override the model, e.g.
`{"pool": true, "storeys": 2}`. Pick another model with `--model ollama:qwen3-vl:32b` or the
`HOUSE_LOCATOR_VLM` variable; the backend interface is in `vlm.py` so a paid API can be added.

On the 8B model a single photo takes about a minute on an M-series Mac. It gets storeys, roof
form, colours, text and setting right on the test photos, but is unreliable on garage and
shutters and sometimes contradicts its own description. The evaluation harness (phase 7) is
where to measure that properly; a larger model is the first thing to try if it matters.

## Ranking (phase 5)

```sh
uv run house-locator rank 26027 -a case/attributes.json --plot 850 --tol 0.15 \
    --out case/ranked.geojson --report case/report.md
```

`rank` runs the candidate search, derives attributes for each candidate from the store, and
scores them against the photo attributes. The candidate side needs no imagery:

| field | derived from |
| --- | --- |
| storeys | BD TOPO floor count (levels including the ground floor), else height / 3.1 m |
| building_type | apartment if BD TOPO counts 3+ dwellings; else detached / semi / terraced from hard buildings on other parcels touching the main building |
| footprint_shape | main cadastre building outline: rectangularity and corner count after 1.5 m simplification; U vs T by number of notches |
| frontage_m | long side of the main building's minimum rotated rectangle |
| roof_material | BD TOPO roof code, first digit (tiles / slate / metal / concrete / other); the code list is read from the data, not an official table |
| outbuildings | other hard buildings plus light structures on the property |
| terrain | ground altitude range across the main BD TOPO building (needs a store ingested after phase 5) |

Scoring: each field known on both sides gives a similarity in [0, 1] (exact match, partial
credit for near misses such as ±1 storey or tile vs tile, relative error for frontage). The
total is the mean weighted by field weight and photo confidence, so unknown fields are
neutral. `coverage` is the share of total weight actually used. Weights live in
`scoring.DEFAULT_WEIGHTS`. The Markdown report lists the per-field comparison and links each
candidate on Géoportail and Google satellite view.

## Imagery features (phase 4)

`rank` fetches a BD ORTHO crop per candidate (zoom 19, about 0.2 m/px, tiles cached under
`data/tiles/`) and computes, with plain thresholds, no model:

| field | method |
| --- | --- |
| pool | compact patch of saturated cyan/blue on the ground (buildings masked out), 6–200 m² |
| roof_colour | median colour of the main building's eroded roof mask, classified in HSV; orthophotos are desaturated so terracotta reads as brown/beige, and the scorer treats red/orange/brown/beige as one group |
| garden | vegetation fraction of the ground: lawn ≥ 50%, paved < 15%, mixed between |
| trees | fraction of shaded (dark) vegetation: many ≥ 20%, few ≥ 4% |

Vegetation = excess-green index or a green hue in HSV, the latter to catch dark canopy.
`--no-imagery` skips this. 584 candidates on Valence take about 2 minutes cold, seconds once
tiles are cached. On a sample of six Valence candidates every pool detection was a real pool,
including above-ground ones, and a neighbour's pool outside the plot was ignored.

```sh
uv run house-locator crops 26027 26027000AA0001 26027000AA0001,26027000AA0001 --out crops/
```

`crops` is the debugging view: the orthophoto with the plot (yellow), buildings (red), main
building (magenta), vegetation (green) and pool (blue) masks, plus the computed features.

Fields still unknown on the candidate side: fence, walls, shutters (not visible from above).

## Plan

1. **Ingestion** (done): per-commune store from the sources above.
2. **Candidate search** (done): filter parcels on approximate plot area (tolerance) and presence
   of a building. Grouping of adjacent parcels to match the summed area is an optional
   fallback, used only when the single-parcel search returns nothing.
3. **Photo attributes** (done): a local vision-language model (Ollama, Qwen3-VL) fills a fixed
   schema from the ground photos. The model is behind an interface so a paid API can replace it.
4. **Candidate attributes** (done): pool, roof colour, garden and trees from BD ORTHO crops
   with classical computer vision; the rest from BD TOPO and the cadastre (phase 5).
5. **Scoring** (done): per-field comparison with tolerances and weights, ranked GeoJSON and
   a Markdown report.
6. **Verification**: contact sheets for the top candidates and a VLM comparative re-rank.
7. **Evaluation**: a benchmark of known houses to tune weights.

Later: LiDAR HD for roof geometry, oblique imagery, Panoramax, historical orthophotos.

## Development

```sh
uv run pytest                 # unit tests
uv run pytest -m network      # live checks against the public endpoints
uv run ruff check . && uv run ruff format .
```
