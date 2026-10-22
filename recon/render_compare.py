"""Side-by-side gravity-aligned top views and elevations for two reconstructions (VGGT vs MASt3R)."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
runs = [(Path(sys.argv[1]), sys.argv[4] if len(sys.argv) > 4 else "A"), (Path(sys.argv[2]), sys.argv[5] if len(sys.argv) > 5 else "B")]
fig, axs = plt.subplots(2, 2, figsize=(22, 20))
for col, (d, name) in enumerate(runs):
    z = np.load(d / "metric_w.npz"); P, c, C = z["P"], z["col"], z["C"]
    cams = json.load(open(d / "cameras.json"))
    keep = np.linalg.norm(P[:, :2] - np.median(C[:, :2], 0), axis=1) < 35; P, c = P[keep], c[keep]
    hi = P[:, 2] > 0.6 * np.percentile(P[:, 2], 99)
    ax = axs[0, col]; ax.scatter(P[hi, 0], P[hi, 1], s=0.6, c=np.clip(c[hi], 0, 1), marker=".", linewidths=0); ax.scatter(C[:, 0], C[:, 1], s=90, c="red", marker="^")
    for k, cam in enumerate(cams): ax.annotate(cam["image"][-5], (C[k, 0], C[k, 1]), color="white", fontsize=14)
    ax.set_title(f"{name}: top view, upper 40% of heights"); ax.set_facecolor("black"); ax.set_aspect("equal")
    ax = axs[1, col]; ax.scatter(P[:, 0], P[:, 2], s=0.3, c=np.clip(c, 0, 1), marker=".", linewidths=0); ax.set_ylim(-1, np.percentile(P[:, 2], 99.5) * 1.2); ax.set_title(f"{name}: elevation (x, height m)"); ax.set_facecolor("black"); ax.set_aspect("equal")
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=80); print("wrote", sys.argv[3])
