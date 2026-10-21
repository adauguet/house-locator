import numpy as np
from shapely.geometry import box

from house_locator import imagery, ortho
from house_locator.imagery import classify_colour, detect_pool, rgb_to_hsv, vegetation


def synthetic_crop(w=100, h=100, colour=(120, 120, 120)):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = colour
    # 0.2 m/px at the equator-ish: pick lat 0 so ground_res == res.
    return ortho.Crop(img, x0=0.0, y0=h * 0.2, res=0.2, lat=0.0)


def test_rgb_to_hsv_matches_known_values():
    img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    h, s, v = rgb_to_hsv(img)
    assert np.allclose(h[0], [0, 120, 240, 0])
    assert np.allclose(s[0], [1, 1, 1, 0])
    assert np.allclose(v[0], [1, 1, 1, 1])


def test_pool_detected_only_within_size_range():
    crop = synthetic_crop()
    ground = np.ones((100, 100), dtype=bool)
    # 20x20 px pool at 0.2 m/px = 16 m²
    crop.image[40:60, 40:60] = (40, 170, 220)
    pool, area = detect_pool(crop, ground)
    assert pool and abs(area - 16.0) < 0.5
    # A 2x2 px speck (0.16 m²) is not a pool.
    crop2 = synthetic_crop()
    crop2.image[10:12, 10:12] = (40, 170, 220)
    assert detect_pool(crop2, ground)[0] is False
    # Blue on a roof (outside ground mask) is ignored.
    ground2 = ground.copy()
    ground2[40:60, 40:60] = False
    assert detect_pool(crop, ground2)[0] is False


def test_colour_classes():
    assert classify_colour((178, 72, 50)) == "red"  # terracotta tiles
    assert classify_colour((110, 110, 115)) == "grey"
    assert classify_colour((235, 235, 230)) == "white"
    assert classify_colour((35, 35, 38)) == "black"
    assert classify_colour((120, 85, 60)) == "brown"
    assert classify_colour((210, 190, 150)) == "beige"


def test_vegetation_fraction():
    crop = synthetic_crop(colour=(150, 150, 150))
    crop.image[:50] = (70, 140, 60)  # grass on the top half
    ground = np.ones((100, 100), dtype=bool)
    veg, shaded = vegetation(crop, ground)
    assert abs(veg - 0.5) < 0.01
    assert shaded == 0.0


def test_rasterize_and_pixel_transform_roundtrip():
    # A 10x10 m square in Lambert-93 near Valence; its mask should be ~ (10/ground_res)² px.
    plot = box(850000, 6425000, 850010, 6425010)
    # Offline: build the crop grid by hand from the 3857 bounds.
    arr = np.zeros((60, 60, 3), dtype=np.uint8)
    xs, ys = ortho._to_3857.transform([850000, 850010], [6425000, 6425010])
    res = (xs[1] - xs[0]) / 40  # 40 px across the square
    c = ortho.Crop(arr, x0=xs[0] - 10 * res, y0=ys[1] + 10 * res, res=res, lat=44.9)
    mask = imagery.rasterize(c, [plot])
    assert 1500 < mask.sum() < 1800  # ~40x40 (Mercator y-scale differs slightly from x)


def test_tile_res():
    assert abs(ortho.tile_res(19) - 0.2986) < 0.001
