"""Quick-look renders of a VGGT cloud: gravity-aligned top view and two elevations."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = Path(sys.argv[1])
z = np.load(d / "pred.npz")
pts, conf, rgb = z["points"], z["conf"], z["rgb"]
cams = json.load(open(d / "cameras.json"))
thr = float(sys.argv[2]) if len(sys.argv) > 2 else max(np.quantile(conf, 0.5), 1.5)
m = conf > thr
xyz = pts[m]; col = rgb[m] / 255.0
# drop far outliers
r = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
keep = r < np.quantile(r, 0.98)
xyz, col = xyz[keep], col[keep]

# gravity: the ground is the dominant plane among low-variance directions; use PCA of the
# whole cloud and take the normal of the plane fitted to the lowest-variance axis as "up".
c = xyz.mean(axis=0)
u, s, vt = np.linalg.svd(xyz - c, full_matrices=False)
up = vt[2]
# orient up so that cameras are above the mean of the cloud (cameras ~1.6 m above ground)
cc = np.array([k["centre"] for k in cams])
if np.mean((cc - c) @ up) < 0:
    up = -up
# build frame: up, and two horizontal axes
a = vt[0] - (vt[0] @ up) * up; a /= np.linalg.norm(a)
b = np.cross(up, a)
R = np.stack([a, b, up])  # rows
P = (xyz - c) @ R.T
C = (cc - c) @ R.T

fig, axs = plt.subplots(1, 3, figsize=(24, 8))
for ax, (i, j, name) in zip(axs, [(0, 1, "top view (x,y)"), (0, 2, "elevation (x,z)"), (1, 2, "elevation (y,z)")]):
    ax.scatter(P[:, i], P[:, j], s=0.3, c=col, marker=".", linewidths=0)
    ax.scatter(C[:, i], C[:, j], s=80, c="red", marker="^")
    for k, cam in enumerate(cams):
        ax.annotate(cam["image"][-5:-4], (C[k, i], C[k, j]), color="red", fontsize=12)
    ax.set_aspect("equal"); ax.set_title(name); ax.set_facecolor("black")
plt.tight_layout(); plt.savefig(d / "views.png", dpi=110)
print("wrote", d / "views.png", "points", len(P))
np.save(d / "aligned.npy", np.hstack([P, col]))
