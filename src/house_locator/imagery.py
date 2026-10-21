"""Classical computer-vision features from a BD ORTHO crop of one candidate property.

Everything is thresholds on HSV / excess-green, deliberately simple: it runs over thousands
of candidates in minutes and its failure modes are easy to see on the contact sheets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage

from .attributes import Colour, Garden, Trees
from .ortho import Crop

POOL_MIN_M2 = 6.0
POOL_MAX_M2 = 200.0


@dataclass
class ImageryFeatures:
    pool: bool
    pool_area_m2: float
    roof_colour: Colour | None
    roof_rgb: tuple[int, int, int] | None
    vegetation_fraction: float
    tree_fraction: float
    garden: Garden
    trees: Trees
    ground_pixels: int


def rasterize(crop: Crop, geoms: list[shapely.Geometry]) -> np.ndarray:
    """Boolean mask of the union of `geoms` (EPSG:2154) on the crop's pixel grid."""
    h, w = crop.image.shape[:2]
    img = Image.new("1", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for g in geoms:
        pg = crop.to_pixels(g)
        for poly in getattr(pg, "geoms", [pg]):
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            draw.polygon(list(poly.exterior.coords), fill=1)
            for ring in poly.interiors:
                draw.polygon(list(ring.coords), fill=0)
    return np.asarray(img, dtype=bool)


def rgb_to_hsv(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised RGB uint8 -> H in degrees [0, 360), S and V in [0, 1]."""
    rgb = img.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(axis=-1)
    delta = v - rgb.min(axis=-1)
    s = np.where(v > 0, delta / np.maximum(v, 1e-6), 0.0)
    h = np.zeros_like(v)
    nz = delta > 1e-6
    rm, gm, bm = (v == r) & nz, (v == g) & nz & (v != r), (v == b) & nz & (v != r) & (v != g)
    d = np.maximum(delta, 1e-6)
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    return (h * 60.0) % 360.0, s, v


def detect_pool(crop: Crop, ground: np.ndarray) -> tuple[bool, float]:
    """Pool = a compact patch of saturated cyan/blue on the ground (not on a roof)."""
    h, s, v = rgb_to_hsv(crop.image)
    blue = (h >= 170) & (h <= 230) & (s >= 0.25) & (v >= 0.45) & ground
    blue = ndimage.binary_opening(blue, iterations=1)
    labels, n = ndimage.label(blue)
    if n == 0:
        return False, 0.0
    sizes = ndimage.sum(blue, labels, index=range(1, n + 1)) * crop.pixel_area_m2
    best = float(max(sizes))
    return POOL_MIN_M2 <= best <= POOL_MAX_M2, best


def classify_colour(rgb: tuple[float, float, float]) -> Colour:
    h, s, v = rgb_to_hsv(np.array(rgb, dtype=np.uint8).reshape(1, 1, 3))
    h, s, v = float(h[0, 0]), float(s[0, 0]), float(v[0, 0])
    # Orthophotos are desaturated: terracotta reads at s ~ 0.2-0.4 from above, so the
    # neutral band is narrow and warm hues are classified even at low saturation.
    if v < 0.22:
        return "black"
    warm = h < 45 or h >= 340
    if s < 0.09 or (s < 0.14 and not warm):
        return "white" if v > 0.72 else "grey" if v > 0.3 else "black"
    if h < 18 or h >= 340:
        return "red" if s > 0.35 and v > 0.35 else "brown"
    if h < 45:
        if v > 0.62 and s < 0.3:
            return "beige"
        return "orange" if s > 0.45 and v > 0.5 else "brown"
    if h < 70:
        return "beige" if v > 0.55 else "brown"
    return "other"


def roof_colour(crop: Crop, roof: np.ndarray) -> tuple[Colour | None, tuple[int, int, int] | None]:
    core = ndimage.binary_erosion(roof, iterations=2)
    if core.sum() < 20:
        core = roof
    if core.sum() == 0:
        return None, None
    px = crop.image[core]
    med = tuple(int(x) for x in np.median(px, axis=0))
    return classify_colour(med), med


def vegetation(crop: Crop, ground: np.ndarray) -> tuple[float, float]:
    """Excess-green index on ground pixels: (vegetation fraction, shaded-canopy fraction)."""
    if ground.sum() == 0:
        return 0.0, 0.0
    veg = vegetation_mask(crop.image) & ground
    _, _, v = rgb_to_hsv(crop.image)
    shaded = veg & (v < 0.42)
    n = ground.sum()
    return float(veg.sum() / n), float(shaded.sum() / n)


def vegetation_mask(img: np.ndarray) -> np.ndarray:
    """Excess-green catches lit grass; the HSV branch catches dark tree canopy, which has
    a green hue but little excess green in absolute terms."""
    rgb = img.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    exg = 2 * g - r - b
    h, s, v = rgb_to_hsv(img)
    green_hue = (h >= 60) & (h <= 170) & (s >= 0.18) & (v >= 0.06)
    return (exg > 0.06) | green_hue


def features(
    crop: Crop,
    plot: shapely.Geometry,
    buildings: list[shapely.Geometry],
    main: shapely.Geometry | None,
) -> ImageryFeatures:
    plot_mask = rasterize(crop, [plot])
    bld_mask = rasterize(crop, buildings) if buildings else np.zeros_like(plot_mask)
    ground = plot_mask & ~ndimage.binary_dilation(bld_mask, iterations=2)
    pool, pool_area = detect_pool(crop, ground)
    colour, rgb = roof_colour(crop, rasterize(crop, [main])) if main is not None else (None, None)
    veg, shaded = vegetation(crop, ground)
    garden: Garden = "lawn" if veg >= 0.5 else "paved" if veg < 0.15 else "mixed"
    trees: Trees = "many" if shaded >= 0.2 else "few" if shaded >= 0.04 else "none"
    return ImageryFeatures(
        pool=pool,
        pool_area_m2=round(pool_area, 1),
        roof_colour=colour,
        roof_rgb=rgb,
        vegetation_fraction=round(veg, 3),
        tree_fraction=round(shaded, 3),
        garden=garden,
        trees=trees,
        ground_pixels=int(ground.sum()),
    )
