"""Grounds features per parcel from the LiDAR HD point cloud: slope, drop at the house ends,
trees near the ends, open lawn, hedges on the boundary, low annexes."""
import json, math, os
from pathlib import Path
import laspy, numpy as np, pandas as pd, shapely
from scipy import ndimage
ROOT = Path("/Users/antoinedauguet/Projects/house-locator"); os.environ["HOUSE_LOCATOR_DATA"] = str(ROOT / "data")
import sys; sys.path.insert(0, str(ROOT / "src"))
from house_locator.store import CommuneStore
from house_locator.parcels import assign_to_parcels
LAZ = ROOT / "recon/out/lidar/laz"; OUT = ROOT / "recon/out/lidar/pc"

s = CommuneStore("26027"); parcels = s.read_layer("parcelles").set_index("id")
cad = s.read_layer("batiments_cadastre"); cad = cad[cad["type"] == "01"].reset_index(drop=True)
cad["parcel_id"] = assign_to_parcels(parcels.reset_index()[["id", "geometry"]], cad)["parcel_id"].reindex(cad.index)
main = cad.sort_values("area_m2", ascending=False).drop_duplicates("parcel_id").set_index("parcel_id"); main = main[main.area_m2 >= 50]
roof = pd.read_csv(OUT / "pc_roof_features.csv").set_index("parcel")

def ends_and_sides(b):
    r = shapely.minimum_rotated_rectangle(b); xs, ys = r.exterior.coords.xy; pts = np.array(list(zip(xs, ys))[:4])
    e = [(pts[i], pts[(i + 1) % 4]) for i in range(4)]; lens = [np.linalg.norm(p2 - p1) for p1, p2 in e]
    order = np.argsort(lens); shorts = [e[order[0]], e[order[1]]]; longs = [e[order[2]], e[order[3]]]
    c = np.array(b.centroid.coords[0])
    def zone(edge, depth, width_pad=2.0):
        p1, p2 = edge; mid = (p1 + p2) / 2; d = mid - c; d = d / (np.linalg.norm(d) + 1e-9)
        seg = shapely.LineString([p1, p2]).buffer(width_pad, cap_style="flat")
        return shapely.LineString([mid, mid + d * depth]).buffer(np.linalg.norm(p2 - p1) / 2 + width_pad, cap_style="flat").difference(b.buffer(0.3))
    return [zone(e, 12) for e in shorts], [zone(e, 15) for e in longs], [((p1 + p2) / 2) for p1, p2 in shorts]

rows = []
for t in sorted(LAZ.glob("*.copc.laz")):
    las = laspy.read(t); X = np.asarray(las.x); Y = np.asarray(las.y); Z = np.asarray(las.z); C = np.asarray(las.classification)
    x0, y0 = math.floor(X.min()), math.floor(Y.min())
    # 1 m ground grid from class 2, holes filled by nearest
    g = C == 2; gi = ((X[g] - x0)).astype(int).clip(0, 999); gj = ((Y[g] - y0)).astype(int).clip(0, 999)
    acc = np.zeros((1000, 1000)); cnt = np.zeros((1000, 1000)); np.add.at(acc, (gj, gi), Z[g]); np.add.at(cnt, (gj, gi), 1)
    ground = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan); miss = np.isnan(ground)
    dist, (jy, jx) = ndimage.distance_transform_edt(miss, return_indices=True); ground[miss] = ground[jy[miss], jx[miss]]
    hag = Z - ground[((Y - y0).astype(int)).clip(0, 999), ((X - x0).astype(int)).clip(0, 999)]
    order = np.argsort(X); Xs, Ys, Hs, Cs, Zs = X[order], Y[order], hag[order], C[order], Z[order]
    n_here = 0
    for pid, b in main.iterrows():
        if pid not in parcels.index: continue
        P = parcels.loc[pid].geometry; cx, cy = P.centroid.x, P.centroid.y
        if not (x0 <= cx < x0 + 1000 and y0 <= cy < y0 + 1000): continue
        bb = b.geometry; Pb = P.buffer(4.0); bx0, by0, bx1, by1 = Pb.bounds
        lo, hi = np.searchsorted(Xs, bx0), np.searchsorted(Xs, bx1); m = (Ys[lo:hi] >= by0) & (Ys[lo:hi] <= by1)
        px, py, ph, pc, pz = Xs[lo:hi][m], Ys[lo:hi][m], Hs[lo:hi][m], Cs[lo:hi][m], Zs[lo:hi][m]
        if len(px) < 50: continue
        inP = shapely.contains_xy(P, px, py); inPb = shapely.contains_xy(Pb, px, py)
        f = dict(parcel=pid, plot_m2=round(P.area))
        # ground slope inside the parcel (plane fit on class 2)
        gm = inP & (pc == 2)
        if gm.sum() >= 20:
            A = np.column_stack([px[gm] - cx, py[gm] - cy, np.ones(gm.sum())]); sol, *_ = np.linalg.lstsq(A, pz[gm], rcond=None)
            f["ground_slope_deg"] = round(math.degrees(math.atan(math.hypot(sol[0], sol[1]))), 1); f["ground_range_m"] = round(float(np.percentile(pz[gm], 95) - np.percentile(pz[gm], 5)), 2)
        end_zones, side_zones, end_mids = ends_and_sides(bb)
        # ground level in each end zone and side zone (median class-2 z within 6 m of the wall)
        gz = []
        for zn in end_zones + side_zones:
            zm = (pc == 2) & shapely.contains_xy(zn.intersection(Pb), px, py)
            gz.append(float(np.median(pz[zm])) if zm.sum() >= 8 else np.nan)
        f["ground_end_a"], f["ground_end_b"], f["ground_side_a"], f["ground_side_b"] = [round(v, 2) if v == v else np.nan for v in gz]
        vals = [v for v in gz if v == v]; f["ground_drop_max"] = round(max(vals) - min(vals), 2) if len(vals) >= 2 else np.nan
        ends = [v for v in gz[:2] if v == v]; sides = [v for v in gz[2:] if v == v]
        f["end_below_sides"] = round(max(sides) - min(ends), 2) if ends and sides else np.nan   # garage under a gable end: that end's ground sits below the garden side
        # trees: class 5 (high vegetation) with hag >= 5 m, within parcel + 4 m
        tm = inPb & (pc == 5) & (ph >= 5.0)
        f["canopy_pts"] = int(tm.sum()); f["canopy_max_h"] = round(float(ph[tm].max()), 1) if tm.any() else 0.0
        cell = 1.0
        if tm.any():
            ci = ((px[tm] - bx0) / cell).astype(int); cj = ((py[tm] - by0) / cell).astype(int); occ = np.zeros((cj.max() + 1, ci.max() + 1), bool); occ[cj, ci] = True
            f["canopy_m2"] = int(occ.sum())
        else: f["canopy_m2"] = 0
        best = (0, 0.0)
        for zn in end_zones:
            em = tm & shapely.contains_xy(zn, px, py); 
            if em.sum() > best[0]: best = (int(em.sum()), float(ph[em].max()))
        f["tree_near_end_pts"], f["tree_near_end_h"] = best[0], round(best[1], 1)
        # open ground (lawn/gravel): parcel cells with no returns above 1.5 m, outside buildings
        inside_only = inP; ci = ((px[inside_only] - bx0) / cell).astype(int); cj = ((py[inside_only] - by0) / cell).astype(int)
        H = np.zeros((int((by1 - by0) / cell) + 2, int((bx1 - bx0) / cell) + 2)); np.maximum.at(H, (cj, ci), ph[inside_only])
        seen = np.zeros_like(H, bool); seen[cj, ci] = True
        open_cells = seen & (H < 1.5)
        f["open_m2"] = int(open_cells.sum()); f["open_frac"] = round(float(open_cells.sum() / max(seen.sum(), 1)), 2)
        # open ground on each long side within 15 m (the lawn side)
        best_side = 0
        for zn in side_zones:
            zi = zn.intersection(P)
            if zi.is_empty: continue
            sm = inP & (ph < 1.5) & shapely.contains_xy(zi, px, py)
            si = ((px[sm] - bx0) / cell).astype(int); sj = ((py[sm] - by0) / cell).astype(int); o = np.zeros_like(H, bool); o[sj, si] = True
            best_side = max(best_side, int(o.sum()))
        f["lawn_side_m2"] = best_side
        # hedges: share of the boundary with vegetation 0.8-4 m within 1.5 m
        ring = P.exterior; n_s = max(int(ring.length), 8); hits = 0
        hm = (pc >= 3) & (pc <= 5) & (ph >= 0.8) & (ph <= 4.0)
        hx, hy = px[hm], py[hm]
        for k in range(n_s):
            q = ring.interpolate(k / n_s, normalized=True); 
            if ((hx - q.x) ** 2 + (hy - q.y) ** 2 < 1.5 ** 2).any(): hits += 1
        f["hedge_frac"] = round(hits / n_s, 2)
        # low annexes: class 6 points in the parcel, 2-4.5 m high, outside the main footprint
        am = inP & (pc == 6) & (ph >= 2.0) & (ph <= 4.5) & ~shapely.contains_xy(bb.buffer(0.5), px, py)
        if am.any():
            ai = ((px[am] - bx0) / cell).astype(int); aj = ((py[am] - by0) / cell).astype(int); o = np.zeros_like(H, bool); o[aj, ai] = True; f["annex_m2"] = int(o.sum())
        else: f["annex_m2"] = 0
        rows.append(f); n_here += 1
    print(t.name, "parcels", n_here, flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "pc_ground_features.csv", index=False); print(len(df), "parcels")
print(df.describe().T[["mean", "50%", "max"]].round(2).to_string())
