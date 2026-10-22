"""Debug render of one building's class-6 points: top view by height, residual bumps, roof-return gaps."""
import sys, math, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "/Users/antoinedauguet/Projects/house-locator/recon")
from pc_roofs import ransac_planes
OUT = Path("/Users/antoinedauguet/Projects/house-locator/recon/out/lidar/pc")
def render(pid, cell=0.2, k=6):
    P = np.load(OUT / f"pts_{pid}.npy"); xyz = P[:, :3]
    mn = xyz[:, :2].min(0) - 1; mx = xyz[:, :2].max(0) + 1; W = int((mx[0] - mn[0]) / cell) + 1; H = int((mx[1] - mn[1]) / cell) + 1
    def grid(vals, agg=np.maximum):
        g = np.full((H, W), np.nan, np.float32); ix = ((xyz[:, 0] - mn[0]) / cell).astype(int); iy = (H - 1 - (xyz[:, 1] - mn[1]) / cell).astype(int)
        g2 = np.full((H, W), -np.inf, np.float32); np.maximum.at(g2, (iy, ix), vals); g2[~np.isfinite(g2)] = np.nan; return g2
    hz = grid(xyz[:, 2] - np.nanpercentile(xyz[:, 2], 2))
    planes, rest = ransac_planes(xyz)
    def zplane(p, xy): return p["c"][2] - ((xy - p["c"][:2]) @ p["n"][:2]) / p["n"][2]
    for p in planes: p["slope"] = math.degrees(math.acos(min(1, p["n"][2]))); p["az"] = math.degrees(math.atan2(p["n"][1], p["n"][0])) % 360; p["area"] = len(p["idx"]) / 25
    pitched = sorted([p for p in planes if 20 <= p["slope"] <= 70 and p["area"] >= 3], key=lambda p: -p["area"])
    res = np.zeros(len(xyz))
    if len(pitched) >= 2:
        A = pitched[0]; opp = [p for p in pitched[1:] if abs(((p["az"] - A["az"] + 180) % 360) - 180) > 140]; B = opp[0] if opp else pitched[1]
        res = xyz[:, 2] - np.minimum(zplane(A, xyz[:, :2]), zplane(B, xyz[:, :2]))
    rg = grid(res.astype(np.float32))
    def colour(g, lo, hi, cmap):
        v = np.clip((np.nan_to_num(g, nan=lo) - lo) / (hi - lo), 0, 1); c = cv2.applyColorMap((v * 255).astype(np.uint8), cmap)[..., ::-1]; c[np.isnan(g)] = (15, 15, 15); return c
    tiles = [colour(hz, 0, 8, cv2.COLORMAP_TURBO), colour(rg, -1.0, 1.5, cv2.COLORMAP_JET)]
    # plane membership
    lab = np.full((H, W, 3), 15, np.uint8); pal = [(230, 80, 80), (80, 160, 230), (90, 200, 90), (230, 200, 60), (200, 100, 220), (80, 220, 220), (250, 150, 80), (160, 160, 160)]
    for i, p in enumerate(planes):
        ix = ((xyz[p["idx"], 0] - mn[0]) / cell).astype(int); iy = (H - 1 - (xyz[p["idx"], 1] - mn[1]) / cell).astype(int); lab[iy, ix] = pal[i % len(pal)]
    tiles.append(lab)
    sheet = np.full((H * k + 22, (W * k + 8) * 3, 3), 25, np.uint8)
    for i, (t, name) in enumerate(zip(tiles, ["height above eave (0-8 m)", "residual to 2-plane roof (-1..+1.5 m)", "RANSAC planes"])):
        sheet[22:, i * (W * k + 8):i * (W * k + 8) + W * k] = cv2.resize(t, (W * k, H * k), interpolation=cv2.INTER_NEAREST)
        cv2.putText(sheet, name, (i * (W * k + 8) + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(str(OUT / f"render_{pid}.png"), sheet[..., ::-1]); return [(round(p["slope"]), round(p["az"]), round(p["area"], 1)) for p in planes]
if __name__ == "__main__":
    for pid in sys.argv[1:]: print(pid, render(pid))
