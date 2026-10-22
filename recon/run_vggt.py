"""Run VGGT on a folder of photos; save point cloud (PLY), cameras, and quick-look renders."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

src = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
device = sys.argv[3] if len(sys.argv) > 3 else ("mps" if torch.backends.mps.is_available() else "cpu")

paths = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
print(f"{len(paths)} images, device={device}")
images = load_and_preprocess_images([str(p) for p in paths])  # (S,3,H,W), width 518
print("input", tuple(images.shape))

t0 = time.time()
model = VGGT()
model.load_state_dict(torch.load(sys.argv[4] if len(sys.argv) > 4 else "model.pt", map_location="cpu"))
model = model.to(device).eval()
print(f"model loaded in {time.time() - t0:.1f}s")

t0 = time.time()
with torch.no_grad():
    pred = model(images.to(device))
print(f"inference {time.time() - t0:.1f}s")

extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
pred["extrinsic"], pred["intrinsic"] = extr, intr
P = {k: v.float().cpu().numpy().squeeze(0) for k, v in pred.items() if isinstance(v, torch.Tensor)}
depth = P["depth"]  # S,H,W,1
conf = P["depth_conf"]  # S,H,W
pts = unproject_depth_map_to_point_map(depth, P["extrinsic"], P["intrinsic"])  # S,H,W,3
rgb = (images.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)  # S,H,W,3

np.savez_compressed(out / "pred.npz", points=pts, conf=conf, rgb=rgb, wpoints=P["world_points"], wconf=P["world_points_conf"], extrinsic=P["extrinsic"], intrinsic=P["intrinsic"], depth=depth)
json.dump({"images": [p.name for p in paths]}, open(out / "images.json", "w"))

# camera centres: extrinsic is world->cam (3x4); centre = -R^T t
cams = []
for i, E in enumerate(P["extrinsic"]):
    R, t = E[:3, :3], E[:3, 3]
    c = -R.T @ t
    fwd = R.T @ np.array([0, 0, 1.0])
    cams.append({"image": paths[i].name, "centre": c.round(3).tolist(), "forward": fwd.round(3).tolist()})
json.dump(cams, open(out / "cameras.json", "w"), indent=1)
for c in cams:
    print(c)

# PLY of confident points
q = np.quantile(conf, 0.5)
m = conf > max(q, 1.5)
xyz = pts[m]
col = rgb[m]
print(f"points kept: {m.sum()} / {m.size} (conf > {max(q,1.5):.2f})")
with open(out / "points.ply", "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for (x, y, z), (r, g, b) in zip(xyz, col):
        f.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")
print("wrote", out / "points.ply")
