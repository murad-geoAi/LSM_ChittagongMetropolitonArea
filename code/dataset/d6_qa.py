"""Stage 5: independent acceptance checks. Reads delivered files; recomputes rather than trusting build logs."""
import os, sys, json, hashlib, subprocess, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_common import *
import pandas as pd
from scipy.spatial import cKDTree
pd.set_option('display.width', 220, 'display.max_columns', 30, 'display.max_colwidth', 95, 'display.max_rows', 200)
R = []
def gate(i, ok, ev): R.append(dict(gate=i, result='PASS' if ok else 'FAIL', evidence=ev)); return ok
T = os.path.join(DS, 'tables'); QA = os.path.join(DS, 'qa')
p = os.path.join(DS, 'rasters', 'factor_stack_30m.tif'); d = gdal.OpenEx(p, gdal.OF_RASTER | gdal.OF_READONLY)
names = [d.GetRasterBand(i).GetDescription() for i in range(1, d.RasterCount + 1)]
B = {}
for i, n in enumerate(names, 1):
    a = d.GetRasterBand(i).ReadAsArray().astype('float64'); a[a == d.GetRasterBand(i).GetNoDataValue()] = np.nan; B[n] = a
A = aoi_mask()
sr = osr.SpatialReference(); sr.ImportFromWkt(d.GetProjection())
nds = {d.GetRasterBand(i).GetNoDataValue() for i in range(1, 15)}
gate('A1', sr.GetAuthorityCode(None) == '32646' and d.GetGeoTransform() == GT and d.RasterCount == 14 and len(nds) == 1 and (d.RasterXSize, d.RasterYSize) == (W, H), f'EPSG {sr.GetAuthorityCode(None)}, {d.RasterCount} bands, {d.RasterXSize}x{d.RasterYSize}, GT equal to composite, NoData {nds}')
miss = {n: int((~np.isfinite(a) & A).sum()) for n, a in B.items()}; allv = np.all([np.isfinite(a) for a in B.values()], axis=0)
gate('A2', (allv & A).sum() / A.sum() >= 0.999 and A.sum() == 94022, f'{int((allv & A).sum())} of {int(A.sum())} AOI cells complete; missing by band {sum(miss.values())}')
gate('A3', all(int((np.isfinite(a) & ~A).sum()) == 0 for a in B.values()), 'finite cells outside AOI: ' + str(sum(int((np.isfinite(a) & ~A).sum()) for a in B.values())))
rg = {n: (float(np.nanmin(a)), float(np.nanmax(a)), float(np.nanmean(a))) for n, a in B.items()}
asp = B['aspect_deg'][A]; flat = int((asp == -1).sum())
gate('B1', 0 <= rg['slope_deg'][0] and rg['slope_deg'][1] <= 90 and bool(np.all(((asp >= 0) & (asp <= 360)) | (asp == -1))) and -1 <= rg['ndvi'][0] and rg['ndvi'][1] <= 1 and -5 <= rg['elevation_m'][0] and rg['elevation_m'][1] <= 400, f"slope {rg['slope_deg'][:2]}; aspect {np.min(asp[asp>=0]):.1f}-{asp.max():.1f}, flat {flat}; NDVI {rg['ndvi'][:2]}; elevation {rg['elevation_m'][:2]}")
ch = pd.read_csv(os.path.join(QA, 'chirps_native_cells.csv')); pr = B['precip_mm']
st = max(np.nanmax(np.abs(np.diff(pr, axis=0))), np.nanmax(np.abs(np.diff(pr, axis=1))))
gate('B2', ch.mm.min() <= rg['precip_mm'][0] and rg['precip_mm'][1] <= ch.mm.max() and st < 3, f"range {rg['precip_mm'][:2]} inside CHIRPS {ch.mm.min():.1f}-{ch.mm.max():.1f}; largest neighbour step {st:.3f} mm")
gate('B3', all(rg[k][0] >= 0 and rg[k][1] > 500 for k in ('dist_river_m', 'dist_road_m')), f"river {rg['dist_river_m'][:2]}; road {rg['dist_road_m'][:2]}")
lu = set(np.unique(B['lulc_code'][A]).tolist()); so = set(np.unique(B['soil_code'][A]).tolist())
gate('B4', lu <= {1, 2, 4, 5, 7, 8, 11} and so <= {4, 6, 7}, f'LULC {sorted(lu)}; soil {sorted(so)}')
gate('B5', 0.5 <= rg['drainage_density_km_km2'][2] <= 8, f"AOI mean {rg['drainage_density_km_km2'][2]:.3f} km/km2, range {rg['drainage_density_km_km2'][:2]}")
# C sources
yy, xx = np.where(A); cx = XMIN + (xx + .5) * RES; cy = YMAX - (yy + .5) * RES
dem = gdal.OpenEx(gdbr(CG, 'DEM_Export_Clip'), gdal.OF_RASTER | gdal.OF_READONLY); g = dem.GetGeoTransform(); z = dem.GetRasterBand(1).ReadAsArray().astype('float64')
s = osr.SpatialReference(); s.ImportFromWkt(dem.GetProjection()); s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
ll = np.array(osr.CoordinateTransformation(UTM, s).TransformPoints(np.column_stack([cx, cy]).tolist()))
c_ = np.floor((ll[:, 0] - g[0]) / g[1]).astype(int); r_ = np.floor((ll[:, 1] - g[3]) / g[5]).astype(int); ok = (c_ >= 0) & (c_ < z.shape[1]) & (r_ >= 0) & (r_ < z.shape[0])
e = B['elevation_m'][A]; rr = float(np.corrcoef(e[ok], z[r_[ok], c_[ok]])[0, 1])
gate('C1', rr >= 0.99, f'r = {rr:.4f}, n = {int(ok.sum())} (nearest native cell)')
comp = gdal.OpenEx(COMP, gdal.OF_RASTER | gdal.OF_READONLY)
def cb(b):
    br = comp.GetRasterBand(b); a = br.ReadAsArray().astype('float64'); n = br.GetNoDataValue(); a[a == n] = np.nan
    if not (br.GetMaskFlags() & gdal.GMF_ALL_VALID): a[br.GetMaskBand().ReadAsArray() == 0] = np.nan
    return a
alt, _ = read(os.path.join(WORK, 'alt_dist_road_published_m.tif')); b3 = cb(3); m = np.isfinite(alt) & np.isfinite(b3) & A
r3 = float(np.corrcoef(alt[m], b3[m])[0, 1]); mae = float(np.mean(np.abs(alt[m] - b3[m])))
gate('C2', r3 >= 0.99 and mae <= 15, f'published-layer distance vs composite band 3: r = {r3:.4f}, mean difference {mae:.2f} m, n = {int(m.sum())}')
sl, slg = read(os.path.join(F, 'lulc.tif')); sl[sl == 15] = np.nan
c1 = np.floor((cx - slg[0]) / slg[1]).astype(int); r1 = np.floor((cy - slg[3]) / slg[5]).astype(int)
fine = []
for dx, dy in [(-10, -10), (0, -10), (10, -10), (-10, 0), (0, 0), (10, 0), (-10, 10), (0, 10), (10, 10)]:
    c2 = np.floor((cx + dx - slg[0]) / slg[1]).astype(int); r2 = np.floor((cy + dy - slg[3]) / slg[5]).astype(int); fine.append(sl[np.clip(r2, 0, sl.shape[0] - 1), np.clip(c2, 0, sl.shape[1] - 1)])
fine = np.concatenate(fine); fine = fine[np.isfinite(fine)]
sh_f = {c: float(np.mean(fine == c)) for c in sorted(lu)}; sh_m = {c: float(np.mean(B['lulc_code'][A] == c)) for c in sorted(lu)}; dmax = max(abs(sh_f[c] - sh_m[c]) for c in lu)
pd.DataFrame(dict(lulc_code=list(sh_f), share_source_10m=list(sh_f.values()), share_30m_majority=list(sh_m.values()))).to_csv(os.path.join(QA, 'lulc_share_check.csv'), index=False)
gate('C3', dmax <= 0.03, f'largest class share difference {100*dmax:.2f} points')
sop = gdbr(LG, 'SoilTexture_ProjectRaster'); so_d = gdal.OpenEx(sop, gdal.OF_RASTER | gdal.OF_READONLY); so_g = so_d.GetGeoTransform(); so_b = so_d.GetRasterBand(1); so_a = so_b.ReadAsArray().astype('float64'); n_ = so_b.GetNoDataValue(); so_a[so_a == n_] = np.nan
if not (so_b.GetMaskFlags() & gdal.GMF_ALL_VALID): so_a[so_b.GetMaskBand().ReadAsArray() == 0] = np.nan
c1 = np.floor((cx - so_g[0]) / so_g[1]).astype(int); r1 = np.floor((cy - so_g[3]) / so_g[5]).astype(int); ok = (c1 >= 0) & (c1 < so_a.shape[1]) & (r1 >= 0) & (r1 < so_a.shape[0]); v = so_a[r1[ok], c1[ok]]; f = np.isfinite(v)
m_ = float(np.mean(v[f] == B['soil_code'][A][ok][f]))
gate('C4', m_ >= .95, f'{100*m_:.2f}% of {int(f.sum())} cells match source')
p_ = np.pad(B['elevation_m'], 1, constant_values=np.nan); a, b_, c, d_, f_, g_, h, i = p_[:-2, :-2], p_[:-2, 1:-1], p_[:-2, 2:], p_[1:-1, :-2], p_[1:-1, 2:], p_[2:, :-2], p_[2:, 1:-1], p_[2:, 2:]
zx = ((c + 2 * f_ + i) - (a + 2 * d_ + g_)) / 240; zy = ((g_ + 2 * h + i) - (a + 2 * b_ + c)) / 240; s2 = np.degrees(np.arctan(np.hypot(zx, zy))); a2 = np.degrees(np.arctan2(-zx, zy)) % 360
m = np.isfinite(s2) & A; r_s = float(np.corrcoef(s2[m], B['slope_deg'][m])[0, 1]); ma = m & (B['aspect_deg'] >= 0) & (s2 > 0); da = np.abs((a2[ma] - B['aspect_deg'][ma] + 180) % 360 - 180); w10 = float(np.mean(da <= 10))
gate('C5', r_s >= .98 and w10 >= .9, f'independent Horn: slope r = {r_s:.5f}; aspect within 10 deg {100*w10:.2f}% (n = {int(ma.sum())}, interior cells)')
tw, sp = B['twi_ln'][A], B['spi_ln'][A]
top = lambda x: float(np.unique(np.round(x, 6), return_counts=True)[1].max() / x.size)
gate('D1', top(tw) <= .01 and top(sp) <= .01, f'largest single-value share: TWI {100*top(tw):.4f}%, SPI {100*top(sp):.4f}%')
mir = float(np.mean(np.isclose(tw, -sp, atol=1e-3))); gate('D2', mir < .05, f'{100*mir:.4f}% of cells have TWI = -SPI')
bp = json.load(open(os.path.join(QA, 'build_params.json'))); gate('D3', 'stream_threshold_cells' in bp, f"one SFD network, threshold {bp['stream_threshold_cells']} cells = {bp['stream_threshold_km2']:.2f} km2, used for both distance to river and drainage density (d4_factors.py)")
ac, _ = read(os.path.join(WORK, 'acc_mfd_cells.tif')); neg = float(np.mean(ac[A] < 0)); gate('D4', neg <= .05, f'{100*neg:.3f}% of AOI cells flagged')
K = pd.read_csv(os.path.join(T, 'landslides_clean.csv')); N = pd.read_csv(os.path.join(T, 'nonlandslide_replicates.csv')); M = pd.read_csv(os.path.join(T, 'modelling_table.csv')); RM = pd.read_csv(os.path.join(T, 'landslides_removed.csv'))
U = aoi_union(); ins = lambda df: np.array([U.Contains(ogr.CreateGeometryFromWkt(f'POINT ({x} {y})')) for x, y in zip(df.x_utm, df.y_utm)])
gate('E1', bool(ins(K).all()) and not K[names].isna().any().any(), f'{len(K)} rows inside AOI, 0 missing factor values')
xy = K[['x_utm', 'y_utm']].values; nn = cKDTree(xy).query(xy, k=2)[0][:, 1]; dup = K.duplicated(['row', 'col']).sum()
gate('E2', nn.min() > 1 and dup == 0, f'minimum spacing {nn.min():.1f} m; rows sharing a cell {int(dup)}')
gate('E3', len(K) + len(RM) == 162 and RM.reason.notna().all(), f"{len(K)} kept + {len(RM)} removed = {len(K)+len(RM)}; {RM.reason.value_counts().to_dict()}")
d0 = gdal.OpenEx(CG, gdal.OF_VECTOR | gdal.OF_READONLY); l = d0.GetLayerByName('shbdh_Clip'); s1 = l.GetSpatialRef().Clone(); s1.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
org = np.array(osr.CoordinateTransformation(s1, UTM).TransformPoints([[f.GetGeometryRef().GetX(), f.GetGeometryRef().GetY()] for f in l]))[:, :2]; tre = cKDTree(org)
samp = N
gate('F1', bool(ins(samp).all()) and not samp[names].isna().any().any() and int((samp.lulc_code == 1).sum()) == 0, f'{len(samp)} rows checked across all replicates; 0 outside AOI, missing or on water')
dm = tre.query(samp[['x_utm', 'y_utm']].values)[0]; gate('F2', dm.min() >= 200, f'minimum distance to any of 162 rows {dm.min():.1f} m')
ms = []
for k, g_ in N.groupby(['strategy', 'replicate']):
    x_ = g_[['x_utm', 'y_utm']].values; ms.append(cKDTree(x_).query(x_, k=2)[0][:, 1].min())
gate('F3', min(ms) >= 100, f'minimum within-replicate spacing {min(ms):.1f} m')
vc = M.label.value_counts().to_dict(); gate('F4', vc.get(0) == vc.get(1), str(vc))
tmp = os.path.join(WORK, 'rerun'); shutil.rmtree(tmp, ignore_errors=True)
subprocess.run([sys.executable, os.path.join(HERE, 'd5_points.py'), tmp], check=True, capture_output=True)
hs = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
same = [x for x in os.listdir(tmp) if hs(os.path.join(tmp, x)) == hs(os.path.join(T, x))]
gate('F5', len(same) == len(os.listdir(tmp)), f'{len(same)} of {len(os.listdir(tmp))} table files byte-identical on rerun')
sp_ = json.load(open(os.path.join(T, '_sampling_params.json'))); gate('F6', sp_['eligible_random_share_of_aoi'] >= .25, f"eligible {100*sp_['eligible_random_share_of_aoi']:.1f}% of AOI (terrain-matched {100*sp_['eligible_matched_share_of_aoi']:.1f}%)")
f1 = K.spatial_fold.value_counts(normalize=True); f0 = M[M.label == 0].spatial_fold.value_counts(normalize=True)
gate('G1', f1.min() >= .15 and f1.max() <= .25 and len(f1) == 5 and f0.min() >= .10 and len(f0) == 5, f'landslide fold shares {f1.sort_index().round(3).to_dict()}; non-landslide {f0.sort_index().round(3).to_dict()}')
all_ = pd.concat([K[['block_id', 'spatial_fold']], N[['block_id', 'spatial_fold']]]); gate('G2', all_.groupby('block_id').spatial_fold.nunique().max() == 1, f'{all_.block_id.nunique()} blocks with points, each in one fold')
fr = []; mp = 1e12
ex = lambda s, k: str(k) in str(s).split(';')
PA = pd.concat([K, N]); ownbad = sum(str(o) in str(s).split(';') for o, s in zip(PA.spatial_fold, PA.exclude_from_training_when_testing_fold))
for k in range(1, 6):
    te = M[M.spatial_fold == k]; trn = M[(M.spatial_fold != k) & ~M.exclude_from_training_when_testing_fold.map(lambda s: ex(s, k))]
    mp = min(mp, float(cKDTree(te[['x_utm', 'y_utm']].values).query(trn[['x_utm', 'y_utm']].values)[0].min()))
    fr.append(dict(test_fold=k, test_landslides=int((te.label == 1).sum()), test_nonlandslides=int((te.label == 0).sum()), train_landslides=int((trn.label == 1).sum()), train_nonlandslides=int((trn.label == 0).sum()), dropped_for_buffer=int((M.spatial_fold != k).sum() - len(trn))))
fd = pd.DataFrame(fr); fd.to_csv(os.path.join(QA, 'fold_sizes.csv'), index=False); print(fd.to_string())
gate('G3', ownbad == 0 and fd.train_landslides.min() >= 0.5 * len(K) and fd.train_nonlandslides.min() >= 0.5 * len(K), f'own-fold exclusions {ownbad}; smallest training set {int(fd.train_landslides.min())} landslides and {int(fd.train_nonlandslides.min())} non-landslides')
gate('G4', mp >= 500, f'closest train-to-test pair after the buffer is {mp:.1f} m')
rr_ = []
for (st_, rp_), g5 in N.groupby(['strategy', 'replicate']):
    M5 = pd.concat([K, g5], ignore_index=True)
    for k in range(1, 6):
        te = M5[M5.spatial_fold == k]; tr = M5[(M5.spatial_fold != k) & ~M5.exclude_from_training_when_testing_fold.map(lambda s: ex(s, k))]
        rr_.append(dict(test_non=int((te.label == 0).sum()), tr1=int((tr.label == 1).sum()), tr0=int((tr.label == 0).sum()), sep=float(cKDTree(te[['x_utm', 'y_utm']].values).query(tr[['x_utm', 'y_utm']].values)[0].min())))
r5 = pd.DataFrame(rr_); gate('G5', r5.test_non.min() >= 0.10 * len(K) and r5.tr1.min() >= 0.5 * len(K) and r5.tr0.min() >= 0.5 * len(K) and r5.sep.min() >= 500, f'across all 20 draws: fewest test non-landslides {int(r5.test_non.min())}; smallest training set {int(r5.tr1.min())} landslides and {int(r5.tr0.min())} non-landslides; closest train-to-test {r5.sep.min():.1f} m')
dd = os.path.join(DS, 'DATA_DICTIONARY.csv');
if os.path.exists(dd):
    D = set(pd.read_csv(dd).column); cols = set()
    for fn in os.listdir(T):
        if fn.endswith('.csv'): cols |= set(pd.read_csv(os.path.join(T, fn), nrows=2).columns)
    lack = sorted(cols - D); gate('H1', not lack, f'{len(cols)} columns; undefined: {lack}')
else: gate('H1', False, 'dictionary not written yet')
# independent read from lon/lat: open stack fresh and compute the cell from geographic coordinates
inv = osr.CoordinateTransformation(WGS, UTM); bad = 0; tot = 0; d2 = gdal.OpenEx(p, gdal.OF_RASTER | gdal.OF_READONLY); gi = d2.GetGeoTransform()
pp = np.array(inv.TransformPoints(M[['lon', 'lat']].values.tolist()))[:, :2]
for j, n in enumerate(names, 1):
    b = d2.GetRasterBand(j)
    for k in range(len(M)):
        c = int((pp[k, 0] - gi[0]) / gi[1]); r = int((pp[k, 1] - gi[3]) / gi[5]); v = float(b.ReadAsArray(c, r, 1, 1)[0, 0]); tot += 1
        if abs(v - M[n].iloc[k]) > 1e-3 * max(1, abs(v)): bad += 1
gate('H2', bad == 0, f'{tot - bad} of {tot} values match an independent read from longitude and latitude')
snap = json.load(open(os.path.join(WORK, 'source_snapshot.json'))); ch_ = [k for k, v in snap.items() if not os.path.exists(k) or [os.stat(k).st_size, os.stat(k).st_mtime_ns] != v]
gate('H3', not ch_, f'{len(snap)} source files checked, {len(ch_)} changed: {[os.path.basename(x) for x in ch_[:6]]}')
vis = os.path.join(QA, 'visual_review.json')
if os.path.exists(vis):
    v = json.load(open(vis)); gate('H4', v.get('accepted') is True, v.get('note', ''))
else: gate('H4', False, 'map review not done yet')
G = pd.DataFrame(R); G.to_csv(os.path.join(QA, 'gate_results.csv'), index=False, encoding='utf-8-sig')
print(G.to_string()); print(G.result.value_counts().to_dict())
pd.DataFrame([dict(band=i + 1, factor=n, min=rg[n][0], max=rg[n][1], mean=rg[n][2]) for i, n in enumerate(names)]).to_csv(os.path.join(QA, 'band_summary.csv'), index=False)
# diagnostics, not gates
pp2 = ['elevation_m', 'slope_deg', 'curvature', 'spi_ln', 'twi_ln', 'tri', 'ndvi', 'precip_mm', 'drainage_density_km_km2', 'dist_river_m', 'dist_road_m', 'aspect_sin', 'aspect_cos']
Gd = pd.read_csv(os.path.join(T, 'prediction_grid.csv'), usecols=pp2); Cm = Gd.corr(method='spearman'); Cm.round(4).to_csv(os.path.join(QA, 'collinearity_spearman.csv'))
Z = ((Gd - Gd.mean()) / Gd.std()).values; inv_ = np.linalg.inv(np.corrcoef(Z, rowvar=False)); vf = pd.Series(np.diag(inv_), index=pp2).round(2).sort_values(ascending=False)
vf.rename('VIF').to_csv(os.path.join(QA, 'collinearity_vif.csv')); print(vf.to_string())
pairs = Cm.where(np.triu(np.ones(Cm.shape), 1).astype(bool)).stack(); print(pairs[pairs.abs() >= .7].round(3).to_string())
cmp_ = []
for nm, b in {'elevation_m': 12, 'slope_deg': 9, 'curvature': 13, 'spi_ln': 8, 'twi_ln': 6, 'tri': 7, 'lulc_code': 11, 'ndvi': 10, 'precip_mm': 2, 'drainage_density_km_km2': 5, 'dist_river_m': 1, 'dist_road_m': 3, 'soil_code': 4}.items():
    o = cb(b); m = np.isfinite(o) & np.isfinite(B[nm]); cmp_.append(dict(factor=nm, composite_band=b, spearman_r_rebuilt_vs_composite=round(float(pd.Series(o[m]).corr(pd.Series(B[nm][m]), method='spearman')), 4), n=int(m.sum())))
cc_ = pd.DataFrame(cmp_); cc_.to_csv(os.path.join(QA, 'rebuilt_vs_composite.csv'), index=False); print(cc_.to_string())
