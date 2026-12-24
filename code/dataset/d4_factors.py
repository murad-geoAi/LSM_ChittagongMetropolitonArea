"""Stage 3: build 14 factors on the master grid. Sources read-only. Output: DS/rasters/factor_stack_30m.tif"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_common import *
import pandas as pd
from scipy import ndimage, signal
STREAM_T = 300; DD_RADIUS = 500; MAX_FILL_CELLS = 5
ext = json.load(open(os.path.join(WORK, 'ext.json')))['ext']
ox = int(round((XMIN - ext[0]) / RES)); oy = int(round((ext[3] - YMAX) / RES))
def crop(a): return a[oy:oy + H, ox:ox + W]
A = aoi_mask()
dem_p = os.path.join(WORK, 'dem_ext.tif'); dem, gx = read(dem_p); dv = np.isfinite(dem)
def dp(kind, **k):
    o = os.path.join(WORK, f'g_{kind}.tif')
    if os.path.exists(o): os.remove(o)
    gdal.DEMProcessing(o, dem_p, kind, computeEdges=True, **k); return read(o)[0]
slope = dp('slope', alg='Horn', slopeFormat='degree'); aspect = dp('aspect', alg='Horn'); tri = dp('TRI', alg='Riley')
aspect[np.isnan(aspect) & np.isfinite(slope)] = -1
p = np.pad(dem, 1, constant_values=np.nan); L2 = RES * RES
Dc = ((p[1:-1, :-2] + p[1:-1, 2:]) / 2 - p[1:-1, 1:-1]) / L2; Ec = ((p[:-2, 1:-1] + p[2:, 1:-1]) / 2 - p[1:-1, 1:-1]) / L2
curv = -2 * (Dc + Ec) * 100
tci, _ = read(os.path.join(WORK, 'tci.tif')); spi_raw, _ = read(os.path.join(WORK, 'spi.tif')); spi = np.where(spi_raw > 0, np.log(spi_raw), np.nan)
acc, _ = read(os.path.join(WORK, 'acc_mfd.tif')); dr, _ = read(os.path.join(WORK, 'dir_sfd.tif')); st, _ = read(os.path.join(WORK, f'str{STREAM_T}.tif'))
sm = np.isfinite(st) & (st > 0) & dv
def prox(mask):
    src = gdal.GetDriverByName('MEM').Create('', mask.shape[1], mask.shape[0], 1, gdal.GDT_Byte); px = gdal.GetDriverByName('MEM').Create('', mask.shape[1], mask.shape[0], 1, gdal.GDT_Float32)
    for d in (src, px): d.SetGeoTransform(gx); d.SetProjection(wkt())
    src.GetRasterBand(1).WriteArray(mask.astype(np.uint8)); gdal.ComputeProximity(src.GetRasterBand(1), px.GetRasterBand(1), ['VALUES=1', 'DISTUNITS=GEO'])
    return px.GetRasterBand(1).ReadAsArray().astype('float64')
river = prox(sm)
leng = np.zeros(dem.shape); dd = np.abs(dr); leng[sm & (dd % 2 == 1)] = RES * math.sqrt(2); leng[sm & (dd % 2 == 0)] = RES
r = int(DD_RADIUS / RES); y, x = np.ogrid[-r:r + 1, -r:r + 1]; k = ((x * x + y * y) * L2 <= DD_RADIUS ** 2).astype(float)
num = signal.fftconvolve(leng, k, mode='same'); den = signal.fftconvolve(dv.astype(float), k, mode='same') * L2; den[den < L2] = np.nan
ddens = (num / 1000) / (den / 1e6); ddens[ddens < 1e-9] = 0
def road_prox(src, name):
    d = gdal.OpenEx(src, gdal.OF_VECTOR | gdal.OF_READONLY); l = d.GetLayerByName(name) if name else d.GetLayer(0)
    tmp = gdal.VectorTranslate('', d, format='MEM', dstSRS=UTM, layers=[l.GetName()], reproject=True, geometryType='MULTILINESTRING')
    mem = gdal.GetDriverByName('MEM').Create('', dem.shape[1], dem.shape[0], 1, gdal.GDT_Byte); mem.SetGeoTransform(gx); mem.SetProjection(wkt())
    gdal.Rasterize(mem, tmp, burnValues=[1], layers=[tmp.GetLayer(0).GetName()])
    t = tmp.GetLayer(0); km = sum(f.GetGeometryRef().Length() for f in t) / 1000
    return prox(mem.GetRasterBand(1).ReadAsArray() > 0), km
road_full, km_full = road_prox(LG, 'Road'); road_pub, km_pub = road_prox(os.path.join(L, 'Road.shp'), None)
print('road km full', round(km_full, 1), 'published', round(km_pub, 1), 'share', round(km_pub / km_full, 3))
# published subset test: is it concentrated around the landslide points?
d = gdal.OpenEx(CG, gdal.OF_VECTOR | gdal.OF_READONLY); l = d.GetLayerByName('shbdh_Clip'); s0 = l.GetSpatialRef().Clone(); s0.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
P = np.array(osr.CoordinateTransformation(s0, UTM).TransformPoints([[f.GetGeometryRef().GetX(), f.GetGeometryRef().GetY()] for f in l]))[:, :2]
rw = np.floor((YMAX - P[:, 1]) / RES).astype(int); cl = np.floor((P[:, 0] - XMIN) / RES).astype(int)
for n, a_ in (('full', road_full), ('published', road_pub)):
    c = crop(a_); print(f'road {n}: landslide median {np.median(c[rw, cl]):.0f} m, AOI median {np.median(c[A]):.0f} m, ratio {np.median(c[rw, cl]) / np.median(c[A]):.2f}')
def get_ids(s, n):
    dd_ = gdal.OpenEx(s, gdal.OF_VECTOR | gdal.OF_READONLY); ll = dd_.GetLayerByName(n) if n else dd_.GetLayer(0); return [f.GetField('osm_id') for f in ll]
a1, a2 = set(get_ids(os.path.join(L, 'Road.shp'), None)), set(get_ids(LG, 'Road')); print('published osm ids', len(a1), 'also in full', len(a1 & a2))
# warped layers on master grid
w = lambda n, src, alg, nd=None: (warp(src, os.path.join(WORK, n + '.tif'), alg, srcnd=nd), read(os.path.join(WORK, n + '.tif'))[0])[1]
lulc = w('m_lulc', os.path.join(F, 'lulc.tif'), 'mode', 15); ndvi = w('m_ndvi', os.path.join(F, 'ndvi.tif'), 'bilinear', 'nan'); soil = w('m_soil', gdbr(LG, 'SoilTexture_ProjectRaster'), 'near')
ra, rg = read(os.path.join(F, 'rainfall.tif'))
lo = rg[0] + (np.arange(ra.shape[1]) + .5) * rg[1]; la = rg[3] + (np.arange(ra.shape[0]) + .5) * rg[5]; LO, LA = np.meshgrid(lo, la); m = np.isfinite(ra)
b = pd.DataFrame(dict(i=np.floor(LO[m] / .05).astype(int), j=np.floor(LA[m] / .05).astype(int), v=ra[m])).groupby(['i', 'j']).v.agg(['min', 'max', 'size']).reset_index()
print('CHIRPS blocks', len(b), 'non-constant blocks', int((b['min'] != b['max']).sum()))
b['lon'] = (b.i + .5) * .05; b['lat'] = (b.j + .5) * .05; b.rename(columns={'min': 'mm', 'size': 'cells_30m'}).drop(columns=['max']).to_csv(os.path.join(DS, 'qa', 'chirps_native_cells.csv'), index=False)
ct = osr.CoordinateTransformation(UTM, WGS); yy, xx = np.mgrid[0:H, 0:W]; cc = np.array(ct.TransformPoints(np.column_stack([XMIN + (xx.ravel() + .5) * RES, YMAX - (yy.ravel() + .5) * RES]).tolist()))
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
ii = np.arange(b.i.min() - 1, b.i.max() + 2); jj = np.arange(b.j.min() - 1, b.j.max() + 2)
known = b[['i', 'j']].values; tr = cKDTree(known); II, JJ = np.meshgrid(ii, jj, indexing='ij')
_, nearest = tr.query(np.column_stack([II.ravel(), JJ.ravel()])); lat_v = b['min'].values[nearest].reshape(II.shape)   # constant extension to ghost nodes keeps the surface continuous
exact = {(a_, b_): v for a_, b_, v in zip(b.i, b.j, b['min'])}
for ix, i_ in enumerate(ii):
    for jx, j_ in enumerate(jj):
        if (i_, j_) in exact: lat_v[ix, jx] = exact[(i_, j_)]
rgi = RegularGridInterpolator(((ii + .5) * .05, (jj + .5) * .05), lat_v, method='linear', bounds_error=True)
prec = rgi(cc[:, :2]).reshape(H, W)
print('lattice', lat_v.shape, 'known', len(b), 'AOI range', float(prec[A].min()), float(prec[A].max()))
factors = {'elevation_m': crop(dem), 'slope_deg': crop(slope), 'aspect_deg': crop(aspect), 'curvature': crop(curv), 'spi_ln': crop(spi), 'twi_ln': crop(tci), 'tri': crop(tri), 'lulc_code': lulc, 'ndvi': ndvi, 'precip_mm': prec, 'drainage_density_km_km2': crop(ddens), 'dist_river_m': crop(river), 'dist_road_m': crop(road_full), 'soil_code': soil}
extras = {'alt_dist_road_published_m': crop(road_pub), 'acc_mfd_cells': crop(acc)}
log = []
for n, a in factors.items():
    a = a.astype('float64'); miss = ~np.isfinite(a) & A
    filled = 0
    if miss.any():
        idx = ndimage.distance_transform_edt(~np.isfinite(a), return_distances=False, return_indices=True); dist = ndimage.distance_transform_edt(~np.isfinite(a))
        ok = miss & (dist <= MAX_FILL_CELLS); a[ok] = a[idx[0][ok], idx[1][ok]]; filled = int(ok.sum())
    left = int((~np.isfinite(a) & A).sum())
    a[~A] = np.nan; factors[n] = a; log.append(dict(factor=n, aoi_cells_missing_before_fill=int(miss.sum()), filled_from_nearest_valid_within_5_cells=filled, still_missing=left))
L_ = pd.DataFrame(log); L_.to_csv(os.path.join(DS, 'qa', 'gap_fill_log.csv'), index=False); print(L_.to_string())
out = os.path.join(DS, 'rasters', 'factor_stack_30m.tif')
if os.path.exists(out): os.remove(out)
s = gdal.GetDriverByName('GTiff').Create(out, W, H, 14, gdal.GDT_Float32, ['COMPRESS=LZW', 'TILED=YES', 'INTERLEAVE=BAND']); s.SetGeoTransform(GT); s.SetProjection(wkt())
for i, (n, a) in enumerate(factors.items(), 1):
    b_ = s.GetRasterBand(i); b_.SetNoDataValue(ND); b_.SetDescription(n); b_.WriteArray(np.where(np.isfinite(a), a, ND))
s.FlushCache(); s = None
for n, a in extras.items():
    e = a.astype('float64'); e[~A] = np.nan; write_tif(os.path.join(WORK, n + '.tif'), np.where(np.isfinite(e), e, ND), desc=n)
print('stack written', os.path.getsize(out) / 1e6, 'MB')
json.dump(dict(stream_threshold_cells=STREAM_T, stream_threshold_km2=STREAM_T * 900 / 1e6, dd_radius_m=DD_RADIUS, road_km_full=km_full, road_km_published=km_pub), open(os.path.join(DS, 'qa', 'build_params.json'), 'w'), indent=1)
