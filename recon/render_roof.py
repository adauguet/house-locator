import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
d = Path(sys.argv[1]); thr = float(sys.argv[2]); hmin = float(sys.argv[3])
z = np.load(d / "pred.npz"); pts, conf, rgb = z["points"], z["conf"], z["rgb"]
cams = json.load(open(d / "cameras.json")); S = pts.shape[0]
idx = np.broadcast_to(np.arange(S)[:, None, None], conf.shape)
m = conf > thr
xyz, col, who = pts[m], rgb[m] / 255.0, idx[m]
X, Y, Z = xyz[:, 0], -xyz[:, 1], xyz[:, 2]
cc = np.array([c["centre"] for c in cams]); CX, CY, CZ = cc[:, 0], -cc[:, 1], cc[:, 2]
cam_h = np.median(CY)
hi = Y > cam_h + hmin
print("points above cameras+hmin:", int(hi.sum()), "cam height median", round(float(cam_h), 3))
palette = plt.get_cmap("tab10")(np.arange(S) % 10)[:, :3]
fig, axs = plt.subplots(1, 2, figsize=(22, 11))
for ax, c, t in [(axs[0], col[hi], "rgb"), (axs[1], palette[who[hi]], "by photo")]:
    ax.scatter(X[hi], Z[hi], s=0.6, c=c, marker=".", linewidths=0)
    ax.scatter(CX, CZ, s=90, c="red", marker="^")
    for k, cam in enumerate(cams): ax.annotate(cam["image"][-5:-4], (CX[k], CZ[k]), color="white", fontsize=14)
    ax.set_aspect("equal"); ax.set_facecolor("black"); ax.set_title(f"top view of points > cameras + {hmin}, {t}")
plt.tight_layout(); plt.savefig(d / f"roof_{thr}_{hmin}.png", dpi=90)
# depth / conf panels
fig, axs = plt.subplots(3, S, figsize=(4 * S, 9))
for i in range(S):
    axs[0, i].imshow(rgb[i]); axs[0, i].set_title(cams[i]["image"]); axs[0, i].axis("off")
    axs[1, i].imshow(z["depth"][i, ..., 0], cmap="turbo"); axs[1, i].axis("off")
    axs[2, i].imshow(conf[i], cmap="viridis", vmin=0, vmax=5); axs[2, i].axis("off")
plt.tight_layout(); plt.savefig(d / "depth_conf.png", dpi=70); print("ok")
