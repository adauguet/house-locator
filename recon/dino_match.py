"""DINOv2 embedding similarity between the reconstruction template (rotated) and each crop."""
import json, sys
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True, verbose=False).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)
def disc(img):  # img HxWx3 uint8; blank outside the inscribed disc
    h, w = img.shape[:2]; yy, xx = np.ogrid[:h, :w]; d = (yy - h/2)**2 + (xx - w/2)**2 <= (min(h, w)/2 - 1)**2
    out = np.full_like(img, 118); out[d] = img[d]; return out
def rot(img, a):
    h, w = img.shape[:2]; M = cv2.getRotationMatrix2D((w/2, h/2), a, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(118, 118, 118))
@torch.no_grad()
def embed(batch):  # list of HxWx3 uint8
    x = torch.from_numpy(np.stack([cv2.resize(b, (224, 224), interpolation=cv2.INTER_AREA) for b in batch])).to(dev).permute(0, 3, 1, 2).float() / 255
    x = (x - MEAN) / STD
    o = m.forward_features(x)
    cls = o["x_norm_clstoken"]; patch = o["x_norm_patchtokens"].mean(1)
    e = torch.cat([cls, patch], 1); return torch.nn.functional.normalize(e, dim=1)
tdir = Path(sys.argv[1]); cdir = Path(sys.argv[2]); out = Path(sys.argv[3])
tmpl = np.array(Image.open(tdir / "template_rgb.png").convert("RGB"))
tmpl = cv2.GaussianBlur(tmpl, (0, 0), 0.8)
angles = list(range(0, 360, 10))
TE = embed([disc(rot(tmpl, a)) for a in angles])  # 36 x D
meta = json.load(open(cdir / "meta.json")); n = 112  # 28 m at 0.25 m, same as template
scores = []
B = 64
for i in range(0, len(meta), B):
    chunk = meta[i:i+B]; imgs = []
    for mm in chunk:
        im = np.array(Image.open(cdir / f"{mm['parcel']}.png").convert("RGB")); h = im.shape[0]; o = (h - n) // 2
        imgs.append(disc(im[o:o+n, o:o+n]))
    CE = embed(imgs)
    sim = (CE @ TE.T).cpu().numpy()  # B x 36
    for mm, row in zip(chunk, sim): scores.append((mm, row))
import pandas as pd
S = np.stack([r for _, r in scores])  # N x 36
# per-angle z-score: removes rotations whose embedding is generically close to everything
Z = (S - S.mean(0, keepdims=True)) / (S.std(0, keepdims=True) + 1e-6)
best = Z.max(1); idx = Z.argmax(1)
df = pd.DataFrame([dict(parcel=mm["parcel"], dino=float(b), raw=float(S[i, k]), angle=angles[k], x=mm["x"], y=mm["y"]) for i, ((mm, _), b, k) in enumerate(zip(scores, best, idx))])
np.save(out.with_suffix(".sims.npy"), S)
df = df.sort_values("dino", ascending=False).reset_index(drop=True)
df.to_csv(out, index=False); print(df.head(15).to_string()); print("median", round(df.dino.median(), 3), "std", round(df.dino.std(), 3))
