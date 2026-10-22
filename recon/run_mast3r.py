"""MASt3R sparse global alignment on a folder of photos; saves metric point cloud and cameras
in the same layout as the VGGT outputs (pred.npz-like metric_w.npz) for the existing renderers."""
import json, sys, time, os
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "mast3r-src"); sys.path.insert(0, "mast3r-src/dust3r")
from mast3r.model import AsymmetricMASt3R
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
device = sys.argv[3] if len(sys.argv) > 3 else ("mps" if torch.backends.mps.is_available() else "cpu")
SHARED = os.environ.get("SHARED", "0") == "1"; THR = float(os.environ.get("THR", "0")); GRAPH = os.environ.get("GRAPH", "complete")
print("shared_intrinsics", SHARED, "matching_conf_thr", THR, "graph", GRAPH)
ckpt = "mast3r-src/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
paths = sorted(str(p) for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
print(len(paths), "images, device", device)
t0 = time.time(); model = AsymmetricMASt3R.from_pretrained(ckpt).to(device).eval(); print(f"model loaded {time.time()-t0:.1f}s")
imgs = load_images(paths, size=512, verbose=False)
pairs = make_pairs(imgs, scene_graph=GRAPH, prefilter=None, symmetrize=True)
cache = out / "cache"; cache.mkdir(exist_ok=True)
t0 = time.time()
scene = sparse_global_alignment(paths, pairs, str(cache), model, lr1=0.07, niter1=300, lr2=0.01, niter2=300,
                                device=device, opt_depth=True, shared_intrinsics=SHARED, matching_conf_thr=THR)
print(f"alignment {time.time()-t0:.1f}s")
pts3d, depthmaps, confs = scene.get_dense_pts3d(clean_depth=True)
cam2w = scene.get_im_poses().detach().cpu().numpy(); focals = scene.get_focals().detach().cpu().numpy()
P, COL, WHO, CONF = [], [], [], []
cols = scene.get_pts3d_colors() if hasattr(scene, "get_pts3d_colors") else None
for i, (p, c) in enumerate(zip(pts3d, confs)):
    p = p.detach().cpu().numpy().reshape(-1, 3); c = c.detach().cpu().numpy().reshape(-1)
    img = imgs[i]["img"].squeeze(0).permute(1, 2, 0).numpy(); img = (img + 1) / 2  # dust3r normalises to [-1,1]
    H, W = img.shape[:2]
    if p.shape[0] != H * W:  # subsampled depth -> colours at same resolution as pts
        import torch.nn.functional as F
        s = int(round((H * W / p.shape[0]) ** 0.5)); img = F.interpolate(torch.from_numpy(img).permute(2, 0, 1)[None], size=(H // s, W // s), mode="area")[0].permute(1, 2, 0).numpy()
    P.append(p); COL.append(img.reshape(-1, 3)[: len(p)]); WHO.append(np.full(len(p), i)); CONF.append(c)
P = np.concatenate(P); COL = np.concatenate(COL); WHO = np.concatenate(WHO); CONF = np.concatenate(CONF)
C = cam2w[:, :3, 3]
print("points", len(P), "conf quantiles", np.quantile(CONF, [0.25, 0.5, 0.75]).round(2), "focals", focals.round(1))
# gravity from the ground plane (RANSAC on the lowest confident points), metric scale is native
m = CONF > np.quantile(CONF, 0.4); Q = P[m]
rng = np.random.default_rng(0); G = Q[rng.choice(len(Q), min(len(Q), 80000), replace=False)]
best, best_in = None, 0
for _ in range(600):
    s3 = G[rng.choice(len(G), 3, replace=False)]; n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
    if nn < 1e-9: continue
    n /= nn; inl = (np.abs((G - s3[0]) @ n) < 0.15).sum()
    if inl > best_in: best, best_in = (n, s3[0]), inl
n, p0 = best; inl = np.abs((G - p0) @ n) < 0.15; c0 = G[inl].mean(0); _, _, vt = np.linalg.svd(G[inl] - c0, full_matrices=False); n = vt[2]
if np.mean((C - c0) @ n) < 0: n = -n
cam_h = (C - c0) @ n; print("camera heights above fitted ground (m):", cam_h.round(2))
a = np.cross(n, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a); R = np.stack([a, b, n])
tf = lambda x: (x - c0) @ R.T
Pm = tf(P[m]); Cm = tf(C)
np.savez_compressed(out / "metric_w.npz", P=Pm, col=COL[m], who=WHO[m], C=Cm, conf=CONF[m])
json.dump([{"image": os.path.basename(p), "centre": Cm[i].round(3).tolist()} for i, p in enumerate(paths)], open(out / "cameras.json", "w"), indent=1)
print("saved", out / "metric_w.npz", "extent x", Pm[:, 0].min().round(1), Pm[:, 0].max().round(1), "max h", Pm[:, 2].max().round(1))
