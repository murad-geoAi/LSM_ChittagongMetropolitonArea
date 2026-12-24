"""Stage 4: landslide cleaning, non-landslide sampling, spatial folds, modelling tables.
Usage: d5_points.py [output_dir]. No model is fitted here."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_common import *
import pandas as pd
from scipy.spatial import cKDTree
OUTT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DS, 'tables'); os.makedirs(OUTT, exist_ok=True)
BUFFER = 200.0; SPACING = 100.0; N_REP = 10; BLOCK = 2000.0; N_FOLD = 5; WATER = 1; EXCL_M = 545.0
stack = gdal.OpenEx(os.path.join(DS, 'rasters', 'factor_stack_30m.tif'), gdal.OF_RASTER | gdal.OF_READONLY)
NAMES = [stack.GetRasterBand(i).GetDescription() for i in range(1, 15)]
F_ = {}
for i, n in enumerate(NAMES, 1):
    a = stack.GetRasterBand(i).ReadAsArray().astype('float64'); a[a == ND] = np.nan; F_[n] = a
alt = read(os.path.join(WORK, 'alt_dist_road_published_m.tif'))[0]
comp = gdal.OpenEx(COMP, gdal.OF_RASTER | gdal.OF_READONLY)
A = aoi_mask(); V = np.all([np.isfinite(a) for a in F_.values()], axis=0) & A
d = gdal.OpenEx(CG, gdal.OF_VECTOR | gdal.OF_READONLY); l = d.GetLayerByName('shbdh_Clip')
s0 = l.GetSpatialRef().Clone(); s0.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER); ct = osr.CoordinateTransformation(s0, UTM); inv = osr.CoordinateTransformation(UTM, WGS)
rows = [dict(source_fid=f.GetFID(), lon=f.GetGeometryRef().GetX(), lat=f.GetGeometryRef().GetY()) for f in l]
P = pd.DataFrame(rows).sort_values('source_fid').reset_index(drop=True)
xy = np.array(ct.TransformPoints(P[['lon', 'lat']].values.tolist()))[:, :2]; P['x_utm'], P['y_utm'] = xy[:, 0], xy[:, 1]
def rc(x, y): return np.floor((YMAX - y) / RES).astype(int), np.floor((x - XMIN) / RES).astype(int)
P['row'], P['col'] = rc(P.x_utm.values, P.y_utm.values)
tree = cKDTree(xy); removed = []; keep = np.ones(len(P), bool)
for i in range(len(P)):
    if not keep[i]: continue
    for j in sorted(tree.query_ball_point(xy[i], 1.0)):
        if j > i and keep[j]:
            keep[j] = False; removed.append(dict(source_fid=int(P.source_fid[j]), lon=P.lon[j], lat=P.lat[j], reason='repeat location within 1 m', kept_source_fid=int(P.source_fid[i]), distance_m=round(float(np.hypot(*(xy[i] - xy[j]))), 3)))
for (r_, c_), g in P[keep].groupby(['row', 'col']):
    idx = list(g.index)
    for j in idx[1:]:
        keep[j] = False; removed.append(dict(source_fid=int(P.source_fid[j]), lon=P.lon[j], lat=P.lat[j], reason='second point in the same 30 m cell', kept_source_fid=int(P.source_fid[idx[0]]), distance_m=round(float(np.hypot(*(xy[idx[0]] - xy[j]))), 3)))
pd.DataFrame(removed).sort_values('source_fid').to_csv(os.path.join(OUTT, 'landslides_removed.csv'), index=False, encoding='utf-8-sig')
K = P[keep].reset_index(drop=True); ok = V[K.row, K.col]
if not ok.all(): raise SystemExit(f'landslide on invalid cell: {K[~ok]}')
# distance is measured from all 162 original rows, so a removed duplicate still protects its site
yy, xx = np.where(V); cx = XMIN + (xx + .5) * RES; cy = YMAX - (yy + .5) * RES
dl = tree.query(np.column_stack([cx, cy]))[0]
base = (dl >= BUFFER) & (F_['lulc_code'][yy, xx] != WATER)
ls_s = F_['slope_deg'][K.row, K.col]; ls_e = F_['elevation_m'][K.row, K.col]; sl, sh = np.percentile(ls_s, [5, 95]); el, eh = np.percentile(ls_e, [5, 95])
matched = base & (F_['slope_deg'][yy, xx] >= sl) & (F_['slope_deg'][yy, xx] <= sh) & (F_['elevation_m'][yy, xx] >= el) & (F_['elevation_m'][yy, xx] <= eh)
n = len(K); rng = np.random.default_rng(SEED)
def draw(mask):
    pool = np.where(mask)[0]; order = rng.permutation(pool); got = []; pts = np.empty((0, 2))
    for i in order:
        p = np.array([cx[i], cy[i]])
        if len(got) == 0 or np.min(np.hypot(*(pts - p).T)) >= SPACING:
            got.append(i); pts = np.vstack([pts, p])
            if len(got) == n: return np.array(got)
    raise SystemExit('could not place enough points')
recs = []
for strat, mask in (('random', base),):
    for rep in range(1, N_REP + 1):
        g = draw(mask)
        recs.append(pd.DataFrame(dict(point_id=[f'{strat[0]}{rep:02d}_{k:03d}' for k in range(1, n + 1)], strategy=strat, replicate=rep, row=yy[g], col=xx[g], x_utm=cx[g], y_utm=cy[g], min_dist_to_landslide_m=np.round(dl[g], 1))))
N = pd.concat(recs, ignore_index=True)
ll = np.array(inv.TransformPoints(N[['x_utm', 'y_utm']].values.tolist()))[:, :2]; N['lon'], N['lat'] = ll[:, 0], ll[:, 1]
# spatial blocks and folds
def blk(x, y): return (np.floor((x - XMIN) / BLOCK).astype(int) * 1000 + np.floor((YMAX - y) / BLOCK).astype(int))
K['block_id'] = blk(K.x_utm.values, K.y_utm.values); N['block_id'] = blk(N.x_utm.values, N.y_utm.values)
counts = K.block_id.value_counts()
elig_b = pd.Series(blk(cx[base], cy[base])).value_counts()
allb = sorted(set(elig_b.index) | set(counts.index), key=lambda b: (-counts.get(b, 0), -elig_b.get(b, 0), b))
fold_ls = [0] * N_FOLD; fold_el = [0] * N_FOLD; bf = {}
for b in allb:
    if counts.get(b, 0) > 0: f = min(range(N_FOLD), key=lambda i: (fold_ls[i], fold_el[i], i))
    else: f = min(range(N_FOLD), key=lambda i: (fold_el[i], fold_ls[i], i))
    bf[int(b)] = f + 1; fold_ls[f] += int(counts.get(b, 0)); fold_el[f] += int(elig_b.get(b, 0))
# make each fold contiguous: seeded hill-climb on block borders, with fold balance as a hard constraint
frng = np.random.default_rng(SEED + 1); bl = list(bf); cn = {b: int(counts.get(b, 0)) for b in bl}; ce = {b: int(elig_b.get(b, 0)) for b in bl}
def nb(b):
    ix, iy = b // 1000, b % 1000
    return [(ix + dx) * 1000 + (iy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (ix + dx) * 1000 + (iy + dy) in bf]
NB = {b: nb(b) for b in bl}; TOTL = sum(cn.values()); TOTE = sum(ce.values())
def wt(a, b): return 1.0 if a // 1000 == b // 1000 or a % 1000 == b % 1000 else 0.3
def border(): return sum(wt(a, b) for a in bl for b in NB[a] if bf[a] != bf[b]) / 2
def viol(fl, fe): return sum(max(0, .16 - v / TOTL) + max(0, v / TOTL - .24) for v in fl) + sum(max(0, .16 - v / TOTE) + max(0, v / TOTE - .24) for v in fe)
def feasible(fl, fe): return viol(fl, fe) == 0
fl = [sum(cn[b] for b in bl if bf[b] == k) for k in range(1, N_FOLD + 1)]; fe = [sum(ce[b] for b in bl if bf[b] == k) for k in range(1, N_FOLD + 1)]
b0 = border(); print('start border', round(b0, 1), 'feasible', feasible(fl, fe))
for _ in range(120000):
    b = bl[int(frng.integers(len(bl)))]
    if not NB[b]: continue
    new = bf[NB[b][int(frng.integers(len(NB[b])))]]; old = bf[b]
    if new == old: continue
    d_ = sum(wt(b, x) * ((bf[x] != new) - (bf[x] != old)) for x in NB[b])
    v0 = viol(fl, fe); fl[old - 1] -= cn[b]; fl[new - 1] += cn[b]; fe[old - 1] -= ce[b]; fe[new - 1] += ce[b]; v1 = viol(fl, fe)
    if v1 < v0 or (v1 == v0 and d_ <= 0): bf[b] = new
    else: fl[old - 1] += cn[b]; fl[new - 1] -= cn[b]; fe[old - 1] += ce[b]; fe[new - 1] -= ce[b]
print('final border', round(border(), 1), 'landslides per fold', fl, 'eligible share', [round(v / TOTE, 3) for v in fe])
K['spatial_fold'] = K.block_id.map(bf); N['spatial_fold'] = N.block_id.map(bf)
# terrain-matched draws use per-fold quotas equal to each fold's landslide count, because suitable hill cells are spatially clustered
cell_fold = pd.Series(blk(cx, cy)).map(bf).fillna(0).astype(int).values; quota = K.spatial_fold.value_counts().to_dict(); recs2 = []
def draw_quota():
    got = []; pts = np.empty((0, 2))
    for k in range(1, N_FOLD + 1):
        placed = 0; order = rng.permutation(np.where(matched & (cell_fold == k))[0])
        for i in order:
            p = np.array([cx[i], cy[i]])
            if len(got) == 0 or np.min(np.hypot(*(pts - p).T)) >= SPACING:
                got.append(i); pts = np.vstack([pts, p]); placed += 1
                if placed == quota[k]: break
        if placed < quota[k]: raise SystemExit(f'fold {k}: placed {placed} of {quota[k]} terrain-matched points')
    return np.array(got)
for rep in range(1, N_REP + 1):
    g = draw_quota(); recs2.append(pd.DataFrame(dict(point_id=[f't{rep:02d}_{k:03d}' for k in range(1, n + 1)], strategy='terrain_matched', replicate=rep, row=yy[g], col=xx[g], x_utm=cx[g], y_utm=cy[g], min_dist_to_landslide_m=np.round(dl[g], 1))))
M2 = pd.concat(recs2, ignore_index=True); ll2 = np.array(inv.TransformPoints(M2[['x_utm', 'y_utm']].values.tolist()))[:, :2]; M2['lon'], M2['lat'] = ll2[:, 0], ll2[:, 1]
M2['block_id'] = blk(M2.x_utm.values, M2.y_utm.values); M2['spatial_fold'] = M2.block_id.map(bf); N = pd.concat([N, M2], ignore_index=True)
if N.spatial_fold.isna().any(): raise SystemExit('unassigned block')
N['spatial_fold'] = N.spatial_fold.astype(int)
# leakage guard: distance from every point to each fold's territory; 545 m (500 m + one cell diagonal) guarantees >= 500 m between train and test points
from scipy import ndimage
FM = np.zeros((H, W), np.uint8); bid = blk(cx, cy); FM[yy, xx] = pd.Series(bid).map(bf).fillna(0).astype(int).values
DF = {k: ndimage.distance_transform_edt(FM != k) * RES for k in range(1, N_FOLD + 1)}
def excl(df):
    out = []
    for r_, c_, own in zip(df.row, df.col, df.spatial_fold):
        out.append(';'.join(str(k) for k in range(1, N_FOLD + 1) if k != own and DF[k][r_, c_] <= EXCL_M) or 'none')
    return out
K['exclude_from_training_when_testing_fold'] = excl(K); N['exclude_from_training_when_testing_fold'] = excl(N)
MS = ndimage.maximum_filter(np.nan_to_num(F_['slope_deg']), size=5)
K['max_slope_5x5_deg'] = MS[K.row, K.col]; N['max_slope_5x5_deg'] = MS[N.row, N.col]
K['point_id'] = [f'L{v:03d}' for v in range(1, n + 1)]; K['strategy'] = 'landslide'; K['replicate'] = 0
K['min_dist_to_landslide_m'] = 0.0
def add(df):
    for nm in NAMES: df[nm] = F_[nm][df.row, df.col]
    df['aspect_sin'] = np.where(df.aspect_deg < 0, 0, np.sin(np.radians(df.aspect_deg.clip(lower=0)))); df['aspect_cos'] = np.where(df.aspect_deg < 0, 0, np.cos(np.radians(df.aspect_deg.clip(lower=0))))
    df['alt_dist_road_published_m'] = alt[df.row, df.col]
    return df
ID = ['point_id', 'label', 'strategy', 'replicate', 'spatial_fold', 'block_id', 'exclude_from_training_when_testing_fold', 'lon', 'lat', 'x_utm', 'y_utm', 'row', 'col', 'min_dist_to_landslide_m', 'max_slope_5x5_deg']
K['label'] = 1; N['label'] = 0; K = add(K); N = add(N)
extra = ['aspect_sin', 'aspect_cos', 'alt_dist_road_published_m']
K_out = K[ID + NAMES + extra + ['source_fid']]
def rnd(df):
    df = df.copy()
    for c in df.select_dtypes('float').columns:
        df[c] = df[c].round(6 if c not in ('lon', 'lat') else 7)
    return df
rnd(K_out).to_csv(os.path.join(OUTT, 'landslides_clean.csv'), index=False, encoding='utf-8-sig')
rnd(N[ID + NAMES + extra]).to_csv(os.path.join(OUTT, 'nonlandslide_replicates.csv'), index=False, encoding='utf-8-sig')
pri = pd.concat([K_out.drop(columns=['source_fid']), N[(N.strategy == 'random') & (N.replicate == 1)][ID + NAMES + extra]], ignore_index=True)
rnd(pri).to_csv(os.path.join(OUTT, 'modelling_table.csv'), index=False, encoding='utf-8-sig')
# as-built composite values at the same points, for comparison with the original analysis
CB = {'elevation_m': 12, 'slope_deg': 9, 'aspect_deg': 14, 'curvature': 13, 'spi_ln': 8, 'twi_ln': 6, 'tri': 7, 'lulc_code': 11, 'ndvi': 10, 'precip_mm': 2, 'drainage_density_km_km2': 5, 'dist_river_m': 1, 'dist_road_m': 3, 'soil_code': 4}
ab = pri[ID].copy()
for nm, b in CB.items():
    br = comp.GetRasterBand(b); a = br.ReadAsArray().astype('float64'); nd = br.GetNoDataValue(); a[a == nd] = np.nan
    if not (br.GetMaskFlags() & gdal.GMF_ALL_VALID): a[br.GetMaskBand().ReadAsArray() == 0] = np.nan
    ab[nm + '_asbuilt'] = a[pri.row, pri.col]
rnd(ab).to_csv(os.path.join(OUTT, 'modelling_table_asbuilt_composite.csv'), index=False, encoding='utf-8-sig')
G = pd.DataFrame({'row': yy, 'col': xx, 'x_utm': cx, 'y_utm': cy})
for nm in NAMES: G[nm] = F_[nm][yy, xx]
G['aspect_sin'] = np.where(G.aspect_deg < 0, 0, np.sin(np.radians(G.aspect_deg.clip(lower=0)))); G['aspect_cos'] = np.where(G.aspect_deg < 0, 0, np.cos(np.radians(G.aspect_deg.clip(lower=0))))
rnd(G).to_csv(os.path.join(OUTT, 'prediction_grid.csv'), index=False, encoding='utf-8-sig')
json.dump(dict(buffer_m=BUFFER, spacing_m=SPACING, replicates=N_REP, block_m=BLOCK, folds=N_FOLD, seed=SEED, landslides=n, removed=len(removed), eligible_random_share_of_aoi=float(base.sum() / A.sum()), eligible_matched_share_of_aoi=float(matched.sum() / A.sum()), slope_p5_p95=[float(sl), float(sh)], elev_p5_p95=[float(el), float(eh)], block_to_fold={str(k): v for k, v in bf.items()}), open(os.path.join(OUTT, '_sampling_params.json'), 'w'), indent=1, sort_keys=True)
print('landslides', n, 'removed', len(removed), 'eligible', round(base.mean(), 3), 'matched', round(matched.mean(), 3), 'slope', round(sl, 2), round(sh, 2), 'elev', round(el, 1), round(eh, 1))
print('fold landslides', K.spatial_fold.value_counts().sort_index().to_dict(), 'fold nonlandslide primary', pri[pri.label == 0].spatial_fold.value_counts().sort_index().to_dict(), 'blocks', len(bf))
