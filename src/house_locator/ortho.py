"""BD ORTHO crops from the Géoplateforme WMTS (keyless), with an on-disk tile cache.

Tiles are in the PM (Web Mercator, EPSG:3857) tile matrix set; zoom 19 is the deepest level
served, about 0.2 m/px in mainland France.
"""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pyproj
import shapely
from PIL import Image

from .config import USER_AGENT, data_dir

WMTS = "https://data.geopf.fr/wmts"
LAYER = "ORTHOIMAGERY.ORTHOPHOTOS"
ZOOM = 19
TILE = 256
ORIGIN = 20037508.342789244  # half the Web Mercator world width, metres
WORKERS = 8

_to_3857 = pyproj.Transformer.from_crs("EPSG:2154", "EPSG:3857", always_xy=True)


@dataclass
class Crop:
    """An RGB array with the affine mapping between pixels and EPSG:3857 metres."""

    image: np.ndarray  # H x W x 3, uint8
    x0: float  # 3857 x of the left edge
    y0: float  # 3857 y of the top edge
    res: float  # metres per pixel (Web Mercator metres, not ground metres)
    lat: float  # latitude used for the ground-metre correction

    @property
    def ground_res(self) -> float:
        """Approximate ground metres per pixel (Mercator scale corrected)."""
        return self.res * math.cos(math.radians(self.lat))

    @property
    def pixel_area_m2(self) -> float:
        return self.ground_res**2

    def to_pixels(self, geom_2154: shapely.Geometry) -> shapely.Geometry:
        g = shapely.transform(
            geom_2154, lambda xy: np.column_stack(_to_3857.transform(xy[:, 0], xy[:, 1]))
        )
        return shapely.transform(
            g,
            lambda xy: np.column_stack(
                ((xy[:, 0] - self.x0) / self.res, (self.y0 - xy[:, 1]) / self.res)
            ),
        )


def tile_res(zoom: int) -> float:
    return 2 * ORIGIN / (TILE * 2**zoom)


def tile_path(zoom: int, x: int, y: int) -> Path:
    return data_dir() / "tiles" / LAYER / str(zoom) / str(x) / f"{y}.jpg"


def fetch_tile(zoom: int, x: int, y: int, client: httpx.Client | None = None) -> bytes:
    p = tile_path(zoom, x, y)
    if p.exists():
        return p.read_bytes()
    params = {
        "SERVICE": "WMTS",
        "REQUEST": "GetTile",
        "VERSION": "1.0.0",
        "LAYER": LAYER,
        "STYLE": "normal",
        "TILEMATRIXSET": "PM",
        "TILEMATRIX": zoom,
        "TILEROW": y,
        "TILECOL": x,
        "FORMAT": "image/jpeg",
    }
    own = client is None
    c = client or httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT})
    try:
        r = c.get(WMTS, params=params)
        r.raise_for_status()
        data = r.content
    finally:
        if own:
            c.close()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return data


def crop(geom_2154: shapely.Geometry, margin_m: float = 5.0, zoom: int = ZOOM) -> Crop:
    """Fetch and stitch the tiles covering `geom` plus a margin."""
    g = shapely.transform(
        geom_2154, lambda xy: np.column_stack(_to_3857.transform(xy[:, 0], xy[:, 1]))
    )
    minx, miny, maxx, maxy = g.bounds
    lat = math.degrees(math.atan(math.sinh((miny + maxy) / 2 / ORIGIN * math.pi)))
    m = margin_m / math.cos(math.radians(lat))
    minx, miny, maxx, maxy = minx - m, miny - m, maxx + m, maxy + m
    res = tile_res(zoom)
    tx0, tx1 = int((minx + ORIGIN) // (res * TILE)), int((maxx + ORIGIN) // (res * TILE))
    ty0, ty1 = int((ORIGIN - maxy) // (res * TILE)), int((ORIGIN - miny) // (res * TILE))
    coords = [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    with (
        httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}) as c,
        ThreadPoolExecutor(WORKERS) as ex,
    ):
        tiles = list(ex.map(lambda xy: fetch_tile(zoom, xy[0], xy[1], c), coords))
    w, h = (tx1 - tx0 + 1) * TILE, (ty1 - ty0 + 1) * TILE
    mosaic = Image.new("RGB", (w, h))
    for (x, y), data in zip(coords, tiles, strict=True):
        mosaic.paste(
            Image.open(io.BytesIO(data)).convert("RGB"), ((x - tx0) * TILE, (y - ty0) * TILE)
        )
    mx0, my0 = tx0 * res * TILE - ORIGIN, ORIGIN - ty0 * res * TILE
    # Trim the mosaic to the requested bbox.
    px0, py0 = int((minx - mx0) / res), int((my0 - maxy) / res)
    px1, py1 = int(math.ceil((maxx - mx0) / res)), int(math.ceil((my0 - miny) / res))
    arr = np.asarray(mosaic)[py0:py1, px0:px1].copy()
    return Crop(arr, mx0 + px0 * res, my0 - py0 * res, res, lat)
