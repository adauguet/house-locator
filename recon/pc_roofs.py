"""Roof analysis on the LiDAR HD classified point cloud, per cadastre building.

For each main building: RANSAC roof planes -> main pitch, ridge, hip ends; bumps above the
planes -> dormers vs chimneys; gaps in the roof returns -> roof-window (Velux) candidates
(glass gives few or no returns).
"""
import json, math, sys
from pathlib import Path
import laspy, numpy as np, pandas as pd, shapely
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path("/Users/antoinedauguet/Projects/house-locator")
LAZ = ROOT / "recon/out/lidar/laz"; OUT = ROOT / "recon/out/lidar/pc"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

def load_buildings():
    import geopandas as gpd
    from house_locator.store import CommuneStore
    from house_locator.parcels import assign_to_parcels
    import os; os.environ["HOUSE_LOCATOR_DATA"] = str(ROOT / "data")
    s = CommuneStore("26027"); parcels = s.read_layer("parcelles")
    cad = s.read_layer("batiments_cadastre"); cad = cad[cad["type"] == "01"].reset_index(drop=True)
    cad["parcel_id"] = assign_to_parcels(parcels[["id", "geometry"]], cad)["parcel_id"].reindex(cad.index)
    main = cad.sort_values("area_m2", ascending=False).drop_duplicates("parcel_id").set_index("parcel_id")
    return main[main.area_m2 >= 50]

def ransac_planes(P, max_planes=8, thr=0.12, min_pts=40, iters=400, rng=np.random.default_rng(0)):
    rest = np.arange(len(P)); planes = []
    while len(rest) >= min_pts and len(planes) < max_planes:
        X = P[rest]; best = None
        for _ in range(iters):
            i = rng.choice(len(X), 3, replace=False); a, b, c = X[i]
            n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
            if nn < 1e-6: continue
            n /= nn; d = np.abs((X - a) @ n); inl = d < thr
            if best is None or inl.sum() > best[0]: best = (inl.sum(), n, a)
        if best is None or best[0] < min_pts: break
        inl = np.abs((X - best[2]) @ best[1]) < thr
        c0 = X[inl].mean(0); _, _, vt = np.linalg.svd(X[inl] - c0, full_matrices=False); n = vt[2]
        if n[2] < 0: n = -n
        inl = np.abs((X - c0) @ n) < thr
        if inl.sum() < min_pts: break
        planes.append(dict(n=n, c=c0, idx=rest[inl])); rest = rest[~inl]
    return planes, rest

def analyse(pid, poly, pts, cls, inten, density):
    """pts: Nx3 class-6 points of this building; returns a feature dict."""
    f = dict(parcel=pid, n_pts=len(pts))
    if len(pts) < 80: return f
    planes, rest = ransac_planes(pts)
    if not planes: return f
    for p in planes:
        p["slope"] = math.degrees(math.acos(min(1.0, p["n"][2]))); p["az"] = math.degrees(math.atan2(p["n"][1], p["n"][0])) % 360
        p["area"] = len(p["idx"]) / density; p["zmean"] = pts[p["idx"], 2].mean()
    pitched = [p for p in planes if 20 <= p["slope"] <= 70 and p["area"] >= 3]
    flat = [p for p in planes if p["slope"] < 12 and p["area"] >= 3]
    f["n_planes"] = len(planes); f["n_pitched"] = len(pitched); f["flat_area"] = round(sum(p["area"] for p in flat), 1)
    f["roof_area"] = round(sum(p["area"] for p in planes), 1)
    if len(pitched) < 1: return f
    pitched.sort(key=lambda p: -p["area"]); A = pitched[0]
    opp = [p for p in pitched[1:] if abs(((p["az"] - A["az"] + 180) % 360) - 180) > 140]
    B = opp[0] if opp else None
    f["pitch_a"] = round(A["slope"], 1); f["pitch_b"] = round(B["slope"], 1) if B else np.nan
    f["pitch"] = round((A["slope"] + B["slope"]) / 2, 1) if B else round(A["slope"], 1)
    f["slope_area_a"] = round(A["area"], 1); f["slope_area_b"] = round(B["area"], 1) if B else 0.0
    # ridge direction = horizontal, perpendicular to A's normal
    az = math.radians(A["az"]); nh = np.array([math.cos(az), math.sin(az)]); rd = np.array([-nh[1], nh[0]])
    f["ridge_az"] = round(math.degrees(math.atan2(rd[1], rd[0])) % 180, 1)
    main_idx = np.concatenate([A["idx"]] + ([B["idx"]] if B else []))
    # ridge line: intersection of A and B (or top of A)
    if B:
        # points near the intersection: z of both planes equal; solve along nh
        # plane: n.(x-c)=0 -> z = c_z - (nx(x-cx)+ny(y-cy))/nz
        def zplane(p, xy): return p["c"][2] - ((xy - p["c"][:2]) @ p["n"][:2]) / p["n"][2]
        xy = pts[main_idx, :2]; zA, zB = zplane(A, xy), zplane(B, xy)
        roofz = np.minimum(zA, zB); f["ridge_z"] = round(float(np.percentile(roofz, 99)), 2); f["eave_z"] = round(float(np.percentile(roofz, 2)), 2)
        # width across = span of main points along nh; length along ridge
        u = (xy - xy.mean(0)) @ rd; v = (xy - xy.mean(0)) @ nh
        f["ridge_len"] = round(float(np.percentile(u, 99) - np.percentile(u, 1)), 1); f["width"] = round(float(np.percentile(v, 99) - np.percentile(v, 1)), 1)
        # residuals of ALL building points to the two-plane roof model (min of the two planes = the roof surface under them)
        xyall = pts[:, :2]; model = np.minimum(zplane(A, xyall), zplane(B, xyall)); res = pts[:, 2] - model
        # hips: pitched planes with normal along the ridge direction, at the ends
        hips = [p for p in pitched if p is not A and p is not B and abs(abs(((p["az"] - A["az"] + 180) % 360) - 180) - 90) < 35 and p["area"] >= 2.5]
        f["n_hips"] = len(hips); f["hip_area"] = round(sum(p["area"] for p in hips), 1)
        # ends: fraction of the model-roof that is actually missing (hip = points fall below the model at the ends)
        uu = (xyall - xy.mean(0)) @ rd; L = f["ridge_len"]
        for name, sel in (("end_drop_a", uu > L / 2 - 2.5), ("end_drop_b", uu < -L / 2 + 2.5)):
            f[name] = round(float(np.mean(res[sel] < -0.4)), 2) if sel.sum() > 10 else np.nan
        # bumps above the roof model: dormers (>=1.2 m2) vs chimneys (small, tall)
        above = res > 0.35; n_d = n_c = 0; d_area = 0.0
        if above.sum() >= 3:
            Pa = pts[above]; tree = cKDTree(Pa[:, :2]); pairs = tree.query_pairs(0.7)
            lab = np.arange(len(Pa))
            def find(i):
                while lab[i] != i: lab[i] = lab[lab[i]]; i = lab[i]
                return i
            for i, j in pairs: lab[find(i)] = find(j)
            roots = np.array([find(i) for i in range(len(Pa))])
            for r in np.unique(roots):
                m = roots == r
                if m.sum() < 4: continue
                hull_a = shapely.MultiPoint(Pa[m, :2]).convex_hull.area; hmax = float(res[above][m].max())
                cen = Pa[m, :2].mean(0); on_ridge = abs(float((cen - xy.mean(0)) @ nh)) < 0.9
                interior = poly.buffer(-1.0).contains(shapely.Point(cen))  # MultiPolygon-safe
                solid = m.sum() >= 0.5 * density * max(hull_a, 0.5)
                if hull_a >= 1.5 and hmax >= 0.6 and not on_ridge and interior and solid: n_d += 1; d_area += hull_a
                elif hmax >= 0.7 and hull_a < 2.5 and interior: n_c += 1
        f["n_dormers"] = n_d; f["dormer_m2"] = round(d_area, 1); f["n_chimneys"] = n_c
        # holes in the roof returns, inside the footprint: dormer fronts (glass + vertical walls) leave 2-8 m2 gaps
        cell = 0.4; mn = pts[:, :2].min(0) - 0.4; mx = pts[:, :2].max(0) + 0.4
        gw, gh = int((mx[0] - mn[0]) / cell) + 1, int((mx[1] - mn[1]) / cell) + 1
        occ = np.zeros((gh, gw), bool); gi = ((pts[:, :2] - mn) / cell).astype(int); occ[gi[:, 1], gi[:, 0]] = True
        occ = ndimage.binary_closing(occ, iterations=2)
        from PIL import Image as _I, ImageDraw as _D
        im = _I.new("1", (gw, gh), 0); inner = poly.buffer(-1.0)
        for part in getattr(inner, "geoms", [inner]):
            if not part.is_empty: _D.Draw(im).polygon([((x - mn[0]) / cell, (y - mn[1]) / cell) for x, y in part.exterior.coords], fill=1)
        interior_cen = inner
        interior = np.array(im, dtype=bool)
        holes = interior & ~occ; lab2, nl = ndimage.label(holes); n_vx = 0; hole_m2 = 0.0
        for kk in range(1, nl + 1):
            a = (lab2 == kk).sum() * cell * cell
            if 2.0 <= a <= 9.0: n_vx += 1; hole_m2 += a
        f["hole_m2"] = round(hole_m2, 1)
        f["n_hips_drop"] = int((f.get("end_drop_a", 0) or 0) >= 0.35) + int((f.get("end_drop_b", 0) or 0) >= 0.35)
        f["n_holes"] = n_vx
    else:
        f["n_hips"] = np.nan; f["n_dormers"] = np.nan
    return f

KEEP_PTS = set(open(ROOT / "recon/out/lidar/keep_pts.txt").read().split()) if (ROOT / "recon/out/lidar/keep_pts.txt").exists() else set()

if __name__ == "__main__":
    tiles = sorted(LAZ.glob("*.copc.laz")); print(len(tiles), "tiles")
    main = load_buildings(); rows = []
    for t in tiles:
        las = laspy.read(t); X = np.asarray(las.x); Y = np.asarray(las.y); Z = np.asarray(las.z); C = np.asarray(las.classification); I = np.asarray(las.intensity)
        x0, y0 = X.min(), Y.min(); x1, y1 = X.max(), Y.max()
        sel = (C == 6); Xb, Yb, Zb, Ib = X[sel], Y[sel], Z[sel], I[sel]
        order = np.lexsort((Yb, Xb)); Xb, Yb, Zb, Ib = Xb[order], Yb[order], Zb[order], Ib[order]
        gsel = (C == 2); Xg, Yg, Zg = X[gsel], Y[gsel], Z[gsel]; go = np.argsort(Xg); Xg, Yg, Zg = Xg[go], Yg[go], Zg[go]
        density = sel.sum() / 1e6  # placeholder; per-building density computed below
        n_here = 0
        for pid, b in main.iterrows():
            g = b.geometry; bx0, by0, bx1, by1 = g.bounds
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1: continue
            if not (x0 <= g.centroid.x <= x1 and y0 <= g.centroid.y <= y1): continue
            lo, hi = np.searchsorted(Xb, bx0 - 0.5), np.searchsorted(Xb, bx1 + 0.5)
            m = (Yb[lo:hi] >= by0 - 0.5) & (Yb[lo:hi] <= by1 + 0.5)
            px, py, pz, pi = Xb[lo:hi][m], Yb[lo:hi][m], Zb[lo:hi][m], Ib[lo:hi][m]
            inside = shapely.contains_xy(g.buffer(0.4), px, py)
            P = np.column_stack([px[inside], py[inside], pz[inside]])
            if pid in KEEP_PTS: np.save(OUT / f"pts_{pid}.npy", np.column_stack([P, pi[inside]]))
            dens = len(P) / max(g.area, 1.0)
            f = analyse(pid, g, P, None, pi[inside], max(dens, 4.0)); f["density"] = round(dens, 1)
            glo, ghi = np.searchsorted(Xg, bx0 - 4), np.searchsorted(Xg, bx1 + 4); gm = (Yg[glo:ghi] >= by0 - 4) & (Yg[glo:ghi] <= by1 + 4)
            gz = Zg[glo:ghi][gm]
            if len(gz) >= 10:
                f["ground_z"] = round(float(np.median(gz)), 2); f["ground_range"] = round(float(np.percentile(gz, 95) - np.percentile(gz, 5)), 2)
                if "ridge_z" in f: f["ridge_h"] = round(f["ridge_z"] - f["ground_z"], 2); f["eave_h"] = round(f["eave_z"] - f["ground_z"], 2)
            rows.append(f); n_here += 1
        print(t.name, "class6 pts", sel.sum(), "buildings", n_here, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "pc_roof_features.csv", index=False); print(len(df), "buildings analysed")
    print(df.describe().T[["mean", "50%"]].round(2).to_string())
