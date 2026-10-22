"""MASt3R pairwise inference + DUSt3R dense global alignment (PointCloudOptimizer) as an alternative
to the sparse aligner. Outputs the same metric_w.npz layout."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "mast3r-src"); sys.path.insert(0, "mast3r-src/dust3r")
from mast3r.model import AsymmetricMASt3R
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
device = sys.argv[3] if len(sys.argv) > 3 else "mps"
ckpt = "mast3r-src/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
paths = sorted(str(p) for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
model = AsymmetricMASt3R.from_pretrained(ckpt).to(device).eval()
imgs = load_images(paths, size=512, verbose=False)
pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
t0 = time.time(); output = inference(pairs, model, device, batch_size=1, verbose=False); print(f"inference {time.time()-t0:.1f}s")
scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
t0 = time.time(); loss = scene.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01); print(f"dense GA {time.time()-t0:.1f}s loss {loss:.3f}")
scene = scene.clean_pointcloud()
pts = [p.detach().cpu().numpy() for p in scene.get_pts3d()]; confs = [c.detach().cpu().numpy() for c in scene.get_conf()]
cols = [i["img"].squeeze(0).permute(1, 2, 0).numpy() * 0.5 + 0.5 for i in imgs]
C = scene.get_im_poses().detach().cpu().numpy()[:, :3, 3]; focals = scene.get_focals().detach().cpu().numpy().ravel()
print("focals", focals.round(1))
P = np.concatenate([p.reshape(-1, 3) for p in pts]); CONF = np.concatenate([c.reshape(-1) for c in confs]); COL = np.concatenate([c.reshape(-1, 3) for c in cols]); WHO = np.concatenate([np.full(p.reshape(-1, 3).shape[0], i) for i, p in enumerate(pts)])
m = CONF > np.quantile(CONF, 0.4); Q = P[m]
rng = np.random.default_rng(0); G = Q[rng.choice(len(Q), min(len(Q), 80000), replace=False)]
best, best_in = None, 0
for _ in range(600):
    s3 = G[rng.choice(len(G), 3, replace=False)]; n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
    if nn < 1e-9: continue
    n /= nn; inl = (np.abs((G - s3[0]) @ n) < 0.15 * np.ptp(Q[:, 2]) / 10).sum()
    if inl > best_in: best, best_in = (n, s3[0]), inl
n, p0 = best; inl = np.abs((G - p0) @ n) < 0.15 * np.ptp(Q[:, 2]) / 10; c0 = G[inl].mean(0); _, _, vt = np.linalg.svd(G[inl] - c0, full_matrices=False); n = vt[2]
if np.mean((C - c0) @ n) < 0: n = -n
cam_h = (C - c0) @ n; print("camera heights above fitted ground:", cam_h.round(2), "(units as output; metric head)")
a = np.cross(n, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a); R = np.stack([a, b, n]); tf = lambda x: (x - c0) @ R.T
Pm, Cm = tf(P[m]), tf(C)
np.savez_compressed(out / "metric_w.npz", P=Pm, col=COL[m], who=WHO[m], C=Cm, conf=CONF[m])
json.dump([{"image": os.path.basename(p), "centre": Cm[i].round(3).tolist()} for i, p in enumerate(paths)], open(out / "cameras.json", "w"), indent=1)
print("points", len(Pm), "extent x", Pm[:, 0].min().round(1), Pm[:, 0].max().round(1), "max h", Pm[:, 2].max().round(1))
