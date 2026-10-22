import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = Path(sys.argv[1]); thr = float(sys.argv[2])
z = np.load(d / "pred.npz"); pts, conf, rgb = z["points"], z["conf"], z["rgb"]
cams = json.load(open(d / "cameras.json")); S = pts.shape[0]
idx = np.broadcast_to(np.arange(S)[:, None, None], conf.shape)
m = conf > thr
xyz, col, who = pts[m], rgb[m] / 255.0, idx[m]
r = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1); keep = r < np.quantile(r, 0.985)
xyz, col, who = xyz[keep], col[keep], who[keep]
# frame: x right, -y up, z forward (first camera)
X, Y, Z = xyz[:, 0], -xyz[:, 1], xyz[:, 2]
cc = np.array([c["centre"] for c in cams]); CX, CY, CZ = cc[:, 0], -cc[:, 1], cc[:, 2]
palette = plt.get_cmap("tab10")(np.arange(S) % 10)[:, :3]
fig, axs = plt.subplots(2, 2, figsize=(22, 18))
for row, (c, title) in enumerate([(col, "rgb"), (palette[who], "by photo")]):
    ax = axs[row, 0]; ax.scatter(X, Z, s=0.4, c=c, marker=".", linewidths=0); ax.scatter(CX, CZ, s=90, c="red", marker="^")
    for k, cam in enumerate(cams): ax.annotate(cam["image"][-5:-4], (CX[k], CZ[k]), color="white", fontsize=14)
    ax.set_aspect("equal"); ax.set_facecolor("black"); ax.set_title(f"top view, {title} (x, z)")
    ax = axs[row, 1]; ax.scatter(X, Y, s=0.4, c=c, marker=".", linewidths=0); ax.scatter(CX, CY, s=90, c="red", marker="^")
    ax.set_aspect("equal"); ax.set_facecolor("black"); ax.set_title(f"front elevation, {title} (x, up)")
for k in range(S): axs[1, 1].scatter([], [], c=[palette[k]], label=cams[k]["image"][-5:-4])
axs[1, 1].legend(loc="upper right")
plt.tight_layout(); plt.savefig(d / f"views2_{thr}.png", dpi=90); print("points", len(X), "per photo:", np.bincount(who, minlength=S).tolist())
