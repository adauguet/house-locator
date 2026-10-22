"""Rasterise the gravity-aligned cloud into a height map (max per cell), align on the roof axis,
and measure the building."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

d = Path(sys.argv[1]); cell = 0.25
z = np.load(d / "metric_w.npz"); P, col, C = z["P"], z["col"], z["C"]
# building points: 2 m to 12 m high, within 25 m of the camera centroid
centre = np.median(C[:, :2], axis=0)
b = (P[:, 2] > 2.0) & (P[:, 2] < 12) & (np.linalg.norm(P[:, :2] - centre, axis=1) < 25)
B = P[b]
# dominant horizontal axis of roof points (above 6 m)
roof = B[B[:, 2] > 6.0]
c0 = roof[:, :2].mean(axis=0); _, _, vt = np.linalg.svd(roof[:, :2] - c0, full_matrices=False)
ax_ = vt[0]; ang = np.degrees(np.arctan2(ax_[1], ax_[0]))
R = np.array([[ax_[0], ax_[1]], [-ax_[1], ax_[0]]])
Q = (P[:, :2] - c0) @ R.T; QB = Q[b]
print(f"roof axis {ang:.1f} deg from x; roof points {len(roof)}")
# height map over a 40 x 40 m window
ext = 20; n = int(2 * ext / cell)
def grid(pts, hs):
    ix = ((pts[:, 0] + ext) / cell).astype(int); iy = ((pts[:, 1] + ext) / cell).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    g = np.full((n, n), np.nan)
    np.maximum.at(g, (iy[ok], ix[ok]), hs[ok]) if False else None
    g2 = np.full((n, n), -np.inf); np.maximum.at(g2, (iy[ok], ix[ok]), hs[ok]); g2[~np.isfinite(g2)] = np.nan
    return g2
H = grid(Q, P[:, 2])
Hb = grid(QB, P[b][:, 2])
# footprint estimate from cells with building points between 2 and 12 m
mask = np.isfinite(Hb)
mask = ndimage.binary_closing(mask, iterations=2); mask = ndimage.binary_opening(mask, iterations=1)
lab, nl = ndimage.label(mask); sizes = ndimage.sum(mask, lab, range(1, nl + 1)); main = lab == (np.argmax(sizes) + 1)
ys, xs = np.nonzero(main)
L = (xs.max() - xs.min() + 1) * cell; Wd = (ys.max() - ys.min() + 1) * cell
print(f"main building footprint bbox along axis: {L:.1f} m x {Wd:.1f} m, area of mask {main.sum()*cell*cell:.0f} m2")
rh = np.nanmax(Hb); print(f"max height {rh:.1f} m; ridge cells (>{rh-1.5:.1f} m): {(Hb > rh - 1.5).sum()*cell*cell:.0f} m2")
fig, axs = plt.subplots(1, 3, figsize=(27, 9))
extent = [-ext, ext, -ext, ext]
im = axs[0].imshow(np.clip(H, -0.5, 10), origin="lower", extent=extent, cmap="turbo"); plt.colorbar(im, ax=axs[0], label="m"); axs[0].set_title("height map, all points (ridge horizontal)")
im = axs[1].imshow(np.clip(Hb, 2, 10), origin="lower", extent=extent, cmap="turbo"); plt.colorbar(im, ax=axs[1], label="m"); axs[1].set_title("building points only (2-12 m)")
axs[1].contour(main.astype(float), levels=[0.5], extent=extent, colors="white", linewidths=1)
rgbg = np.zeros((n, n, 3))
ix = ((Q[:, 0] + ext) / cell).astype(int); iy = ((Q[:, 1] + ext) / cell).astype(int); ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
order = np.argsort(P[ok][:, 2])  # paint highest last
rgbg[iy[ok][order], ix[ok][order]] = col[ok][order]
axs[2].imshow(rgbg, origin="lower", extent=extent); axs[2].set_title("top-down colour, highest point per cell")
Cq = (C[:, :2] - c0) @ R.T
for a in axs:
    a.scatter(Cq[:, 0], Cq[:, 1], c="red", marker="^", s=80); a.set_xlabel("m along ridge"); a.set_ylabel("m across")
    a.grid(True, color="white", alpha=0.15)
plt.tight_layout(); plt.savefig(d / "dsm.png", dpi=80); np.savez_compressed(d / "dsm.npz", H=H, Hb=Hb, rgb=rgbg, cell=cell, ext=ext, angle=ang)
print("wrote", d / "dsm.png")
