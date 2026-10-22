"""Gravity-align the VGGT cloud on the fitted ground plane and scale it by camera height."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = Path(sys.argv[1]); thr = float(sys.argv[2]); CAM_H = 1.6  # metres, typical handheld listing photo
z = np.load(d / "pred.npz"); pts, conf, rgb = z["points"], z["conf"], z["rgb"]
cams = json.load(open(d / "cameras.json")); S, H, W = conf.shape
cc = np.array([c["centre"] for c in cams])

# ground candidates: bottom 35% of rows, confident
rows = np.broadcast_to(np.arange(H)[None, :, None], conf.shape)
gm = (conf > thr) & (rows > 0.65 * H)
G = pts[gm]; G = G[np.random.default_rng(1).choice(len(G), min(len(G), 60000), replace=False)]
rng = np.random.default_rng(0)
best, best_in = None, 0
for _ in range(400):
    s = G[rng.choice(len(G), 3, replace=False)]
    n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
    if nn < 1e-9: continue
    n /= nn; dist = np.abs((G - s[0]) @ n)
    inl = (dist < 0.01).sum()
    if inl > best_in: best, best_in = (n, s[0]), inl
n, p0 = best
# refine with inliers
inl = np.abs((G - p0) @ n) < 0.01
c0 = G[inl].mean(axis=0); u, s_, vt = np.linalg.svd(G[inl] - c0, full_matrices=False); n = vt[2]
if np.mean((cc - c0) @ n) < 0: n = -n  # cameras are above ground
cam_h = (cc - c0) @ n
scale = CAM_H / np.median(cam_h)
print("ground inliers", int(inl.sum()), "/", len(G), "cam heights (units)", cam_h.round(3).tolist(), "scale", round(float(scale), 2), "m/unit")

a = np.cross(n, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a)
R = np.stack([a, b, n])
def tf(x): return (x - c0) @ R.T * scale
idx = np.broadcast_to(np.arange(S)[:, None, None], conf.shape)
m = conf > thr
P = tf(pts[m]); col = rgb[m] / 255.0; who = idx[m]
C = tf(cc)
r = np.linalg.norm(P[:, :2] - np.median(C[:, :2], axis=0), axis=1); keep = r < 60
P, col, who = P[keep], col[keep], who[keep]
np.savez_compressed(d / "metric.npz", P=P, col=col, who=who, C=C)
palette = plt.get_cmap("tab10")(np.arange(S) % 10)[:, :3]
fig, axs = plt.subplots(2, 2, figsize=(22, 20))
ax = axs[0, 0]; sc = ax.scatter(P[:, 0], P[:, 1], s=0.4, c=np.clip(P[:, 2], -1, 10), cmap="turbo", marker=".", linewidths=0); plt.colorbar(sc, ax=ax, label="height m"); ax.set_title("top view, height")
ax = axs[0, 1]; hi = P[:, 2] > 3.0; ax.scatter(P[hi, 0], P[hi, 1], s=0.8, c=col[hi], marker=".", linewidths=0); ax.set_title("top view, points above 3 m (roof + upper walls), rgb")
ax = axs[1, 0]; ax.scatter(P[hi, 0], P[hi, 1], s=0.8, c=palette[who[hi]], marker=".", linewidths=0); ax.set_title("above 3 m, by photo")
ax = axs[1, 1]; ax.scatter(P[:, 0], P[:, 2], s=0.3, c=col, marker=".", linewidths=0); ax.set_title("elevation (x, height)"); ax.set_ylim(-2, 12)
for ax in axs.flat:
    ax.set_facecolor("black"); ax.set_aspect("equal")
    if ax is not axs[1, 1]:
        ax.scatter(C[:, 0], C[:, 1], s=90, c="red", marker="^")
        for k, cam in enumerate(cams): ax.annotate(cam["image"][-5:-4], (C[k, 0], C[k, 1]), color="white", fontsize=14)
plt.tight_layout(); plt.savefig(d / "metric.png", dpi=85)
print("above-3m points:", int(hi.sum()), "extent x", P[hi, 0].min().round(1), P[hi, 0].max().round(1), "y", P[hi, 1].min().round(1), P[hi, 1].max().round(1), "max h", P[:, 2].max().round(1))
