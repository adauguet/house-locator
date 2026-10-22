"""Top-down colour template from the VGGT cloud at 0.25 m, excluding given photos."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image
d = Path(sys.argv[1]); exclude = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()
z = np.load(d / "metric_w.npz"); P, col, who, C = z["P"], z["col"], z["who"], z["C"]
cams = json.load(open(d / "cameras.json")); names = [c["image"][-5] for c in cams]
keep = np.array([names[w] not in exclude for w in who]); P, col, who = P[keep], col[keep], who[keep]
# centre on the roof points (> 5 m) and align to the ridge axis like dsm.py
roof = P[P[:, 2] > 5.0]; c0 = roof[:, :2].mean(axis=0)
_, _, vt = np.linalg.svd(roof[:, :2] - c0, full_matrices=False); ax_ = vt[0]
R = np.array([[ax_[0], ax_[1]], [-ax_[1], ax_[0]]]); Q = (P[:, :2] - c0) @ R.T
cell, ext = 0.25, 14.0; n = int(2 * ext / cell)
ix = ((Q[:, 0] + ext) / cell).astype(int); iy = ((Q[:, 1] + ext) / cell).astype(int)
ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (P[:, 2] > -1.0) & (P[:, 2] < 12)
order = np.argsort(P[ok][:, 2]); rgb = np.zeros((n, n, 3)); hmap = np.full((n, n), np.nan)
rgb[iy[ok][order], ix[ok][order]] = col[ok][order]; hmap[iy[ok][order], ix[ok][order]] = P[ok][:, 2][order]
seen = np.isfinite(hmap)
# fill holes up to 1.5 m by nearest neighbour
dist, (jy, jx) = ndimage.distance_transform_edt(~seen, return_indices=True)
fill = (~seen) & (dist <= 1.5 / cell)
rgb[fill] = rgb[jy[fill], jx[fill]]; hmap[fill] = hmap[jy[fill], jx[fill]]
mask = seen | fill
img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
Image.fromarray(img).save(d / "template_rgb.png"); Image.fromarray((mask * 255).astype(np.uint8)).save(d / "template_mask.png")
np.savez_compressed(d / "template.npz", rgb=img, mask=mask, height=np.nan_to_num(hmap, nan=-1), cell=cell, ext=ext)
print("template", img.shape, "coverage", round(float(mask.mean()), 2), "house cells (>4m):", int((hmap > 4).sum()))
# preview x4
Image.fromarray(img).resize((n*4, n*4), Image.NEAREST).save(d / "template_preview.png")
