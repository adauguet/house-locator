"""Ten top-down colour renderings of the VGGT cloud, same grid, different aggregation rules."""
import json, numpy as np, cv2, pandas as pd
from scipy import ndimage
z = np.load("out/example/metric_w.npz"); P, col, who, conf = z["P"], z["col"], z["who"], z["conf"] if "conf" in z else None
cams = json.load(open("out/example/cameras.json")); names = [c["image"][-5] for c in cams]
keep = np.array([names[w] != "l" for w in who]) & (P[:, 2] > -0.5) & (P[:, 2] < 14); P, col, who = P[keep], col[keep], who[keep]
if conf is None:  # VGGT run did not save conf in metric_w; recover from pred.npz
    pz = np.load("out/example/pred.npz"); wc = pz["wconf"].reshape(-1); 
    # metric_w kept conf>1.0 points in order; rebuild the same mask
    m = wc > 1.0; conf_all = wc[m]; conf = conf_all[keep] if len(conf_all) == len(keep) else np.ones(len(P))
else: conf = conf[keep]
roof = P[P[:, 2] > 5]; c0 = roof[:, :2].mean(0); _, _, vt = np.linalg.svd(roof[:, :2] - c0, full_matrices=False); ax_ = vt[0]
R = np.array([[ax_[0], ax_[1]], [-ax_[1], ax_[0]]]); Q = (P[:, :2] - c0) @ R.T
cell, ext = 0.15, 14.0; n = int(2 * ext / cell)
ix = ((Q[:, 0] + ext) / cell).astype(int); iy = ((Q[:, 1] + ext) / cell).astype(int); ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
ix, iy, Pz, C, W, Cf = ix[ok], iy[ok], P[ok][:, 2], np.clip(col[ok], 0, 1), who[ok], conf[ok]
cid = iy * n + ix
def agg_mean(mask=None, weights=None):
    m = np.ones(len(cid), bool) if mask is None else mask; w = np.ones(len(cid)) if weights is None else weights
    acc = np.zeros((n * n, 3)); wsum = np.zeros(n * n)
    np.add.at(acc, cid[m], C[m] * w[m, None]); np.add.at(wsum, cid[m], w[m])
    out = np.where(wsum[:, None] > 0, acc / np.maximum(wsum, 1e-9)[:, None], np.nan); return out.reshape(n, n, 3), (wsum > 0).reshape(n, n)
def to_img(rgb, seen=None, bg=20):
    img = (np.nan_to_num(rgb, nan=0) * 255).astype(np.uint8)
    if seen is not None: img[~seen] = bg
    return img
tiles = []
# 1 highest point per cell (reference)
o = np.argsort(Pz); img = np.full((n * n, 3), np.nan); img[cid[o]] = C[o]; tiles.append(("1. highest point per cell (reference)", to_img(img.reshape(n, n, 3), np.isfinite(img[:, 0]).reshape(n, n))))
# 2 lowest point per cell
o = np.argsort(-Pz); img = np.full((n * n, 3), np.nan); img[cid[o]] = C[o]; tiles.append(("2. lowest point per cell (ground under canopy)", to_img(img.reshape(n, n, 3), np.isfinite(img[:, 0]).reshape(n, n))))
# 3 mean colour of all points
rgb, seen = agg_mean(); tiles.append(("3. mean colour of all points in the column", to_img(rgb, seen)))
# 4 median colour
df = pd.DataFrame({"c": cid, "r": C[:, 0], "g": C[:, 1], "b": C[:, 2]}); med = df.groupby("c").median(); img = np.full((n * n, 3), np.nan); img[med.index.values] = med[["r", "g", "b"]].values; tiles.append(("4. median colour per column", to_img(img.reshape(n, n, 3), np.isfinite(img[:, 0]).reshape(n, n))))
# 5 roof layer only: points within 1.2 m of the column top
zmax = np.full(n * n, -np.inf); np.maximum.at(zmax, cid, Pz); top = Pz >= zmax[cid] - 1.2
rgb, seen = agg_mean(top); tiles.append(("5. top layer only: points within 1.2 m of the column maximum", to_img(rgb, seen)))
# 6 ground layer only
rgb, seen = agg_mean(Pz < 1.2); tiles.append(("6. ground layer only (below 1.2 m)", to_img(rgb, seen)))
# 7 confidence-weighted mean
rgb, seen = agg_mean(weights=np.clip(Cf, 0, None) ** 2); tiles.append(("7. confidence-weighted mean (VGGT confidence squared)", to_img(rgb, seen)))
# 8 gaussian splat (continuous, no holes)
acc = np.zeros((n, n, 3)); wsum = np.zeros((n, n)); np.add.at(acc, (iy, ix), C * np.clip(Cf, 0.1, None)[:, None]); np.add.at(wsum, (iy, ix), np.clip(Cf, 0.1, None))
accb = cv2.GaussianBlur(acc, (0, 0), 1.6); wb = cv2.GaussianBlur(wsum, (0, 0), 1.6); spl = np.where(wb[..., None] > 0.05, accb / np.maximum(wb, 1e-6)[..., None], np.nan); tiles.append(("8. Gaussian splat, 25 cm kernel, confidence weights", to_img(spl, wb > 0.05)))
# 9 mean colour inpainted (holes filled by image inpainting, not nearest neighbour)
rgb, seen = agg_mean(top); base = to_img(rgb, seen, bg=0); inp = cv2.inpaint(base, (~seen).astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA); far = ndimage.distance_transform_edt(~seen) > 6; inp[far] = 20; tiles.append(("9. top layer, holes inpainted (Telea), far gaps left dark", inp))
# 10 hillshaded colour: top-layer colour modulated by terrain shading of the height map
H = zmax.reshape(n, n).copy(); H[~np.isfinite(H)] = np.nan; d, (jy, jx) = ndimage.distance_transform_edt(np.isnan(H), return_indices=True); H[np.isnan(H)] = H[jy[np.isnan(H)], jx[np.isnan(H)]]; Hs = ndimage.median_filter(H, 3)
gy, gx = np.gradient(Hs, cell); slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy); az, alt = np.radians(315), np.radians(50)
shade = np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)
sh = (np.nan_to_num(spl, nan=0.08) * (0.3 + 0.7 * shade[..., None]) * 255).astype(np.uint8); sh[~(wb > 0.05)] = 20; tiles.append(("10. splat colour x hillshade of the height map (orthophoto-like)", sh))
# 11 surface normals as colour
nx, ny, nz = -gx, -gy, np.ones_like(gx); nn = np.sqrt(nx**2 + ny**2 + nz**2); nm = (np.stack([nx / nn, ny / nn, nz / nn], -1) * 0.5 + 0.5); nmi = (nm * 255).astype(np.uint8); nmi[~(wb > 0.05)] = 20; tiles.append(("11. surface normal map (colour = slope direction)", nmi))
# 12 per-photo contributions
pal = {"a": (230, 80, 80), "b": (80, 160, 230), "j": (90, 200, 90), "k": (230, 200, 60), "o": (200, 100, 220)}
img = np.full((n, n, 3), 20, np.uint8); cnt = np.zeros((n, n, len(names))); np.add.at(cnt, (iy, ix, W), 1)
dom = cnt.argmax(-1); has = cnt.sum(-1) > 0
for i, nm_ in enumerate(names):
    if nm_ in pal: img[(dom == i) & has] = pal[nm_]
tiles.append(("12. dominant source photo per cell (a red, b blue, j green, k yellow, o purple)", img))
k = 3; tw = n * k; cols_ = 3; rows_ = int(np.ceil(len(tiles) / cols_))
sheet = np.full((rows_ * (tw + 28), cols_ * (tw + 10), 3), 25, np.uint8)
for i, (label, t) in enumerate(tiles):
    r, c = divmod(i, cols_); y, x = r * (tw + 28) + 28, c * (tw + 10)
    sheet[y:y + tw, x:x + tw] = cv2.resize(t, (tw, tw), interpolation=cv2.INTER_NEAREST)
    cv2.putText(sheet, label, (x + 4, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
cv2.imwrite("out/example/renderings.png", sheet[..., ::-1]); print("wrote", sheet.shape)
for i, (label, t) in enumerate(tiles): cv2.imwrite(f"out/example/render_{i+1:02d}.png", cv2.resize(t, (tw, tw), interpolation=cv2.INTER_NEAREST)[..., ::-1])
