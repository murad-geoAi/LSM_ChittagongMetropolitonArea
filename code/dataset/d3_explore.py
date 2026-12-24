import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_common import *
import pandas as pd
from scipy import ndimage, signal
from scipy.spatial import cKDTree
ext = json.load(open(os.path.join(WORK, 'ext.json')))['ext']
A = aoi_mask(); print('AOI cells', int(A.sum()))
ox = int(round((XMIN - ext[0]) / RES)); oy = int(round((ext[3] - YMAX) / RES))
def crop(a): return a[oy:oy + H, ox:ox + W]
dem, gx = read(os.path.join(WORK, 'dem_ext.tif')); print('dem in AOI missing', int((~np.isfinite(crop(dem)) & A).sum()))
dv = np.isfinite(dem)
tci, _ = read(os.path.join(WORK, 'tci.tif')); spi, _ = read(os.path.join(WORK, 'spi.tif')); acc, _ = read(os.path.join(WORK, 'acc_mfd.tif')); dr, _ = read(os.path.join(WORK, 'dir_sfd.tif'))
t, s, c = crop(tci)[A], crop(spi)[A], crop(acc)[A]
print('tci', np.nanmin(t), np.nanmax(t), np.nanmean(t), 'nan', int(np.isnan(t).sum()))
print('spi raw', np.nanmin(s), np.nanmax(s), np.nanmean(s), 'nan', int(np.isnan(s).sum()), 'zeros', int((s == 0).sum()), 'min share', float(np.mean(s == np.nanmin(s))))
print('acc neg share AOI', float(np.mean(c < 0)), 'nan', int(np.isnan(c).sum()), 'min abs', np.nanmin(np.abs(c)))
vt, ct = np.unique(t[np.isfinite(t)], return_counts=True); print('top tci share', float(ct.max() / ct.sum()), vt[ct.argmax()])
ls = np.log(s[s > 0]); print('ln spi', ls.min(), ls.max(), ls.mean(), 'top share', float(np.unique(ls, return_counts=True)[1].max() / ls.size))
print('TWI=-lnSPI share', float(np.mean(np.isclose(t[s > 0], -ls, atol=1e-3))))
print('slope nan?');
for T in (100, 300, 500, 1000, 1500):
    st, _ = read(os.path.join(WORK, f'str{T}.tif')); m = np.isfinite(st) & (st > 0) & dv
    L_ = np.zeros(dem.shape); dd = np.abs(dr)
    L_[m & (dd % 2 == 1)] = 30 * math.sqrt(2); L_[m & (dd % 2 == 0)] = 30
    R = 500; r = int(R / RES); y, x = np.ogrid[-r:r + 1, -r:r + 1]; k = ((x * x + y * y) * RES * RES <= R * R).astype(float)
    num = signal.fftconvolve(L_, k, mode='same'); den = signal.fftconvolve(dv.astype(float), k, mode='same') * RES * RES
    den[den < 1] = np.nan; D = (num / 1000) / (den / 1e6); D[D < 1e-9] = 0
    px = gdal.GetDriverByName('MEM').Create('', dem.shape[1], dem.shape[0], 1, gdal.GDT_Float32); src = gdal.GetDriverByName('MEM').Create('', dem.shape[1], dem.shape[0], 1, gdal.GDT_Byte)
    src.SetGeoTransform(gx); px.SetGeoTransform(gx); src.GetRasterBand(1).WriteArray(m.astype(np.uint8))
    gdal.ComputeProximity(src.GetRasterBand(1), px.GetRasterBand(1), ['VALUES=1', 'DISTUNITS=GEO'])
    pr = px.GetRasterBand(1).ReadAsArray(); dd2 = crop(D)[A]; pa = crop(pr)[A]
    print(f'T={T} ({T*900/1e6:.3f} km2): stream cells AOI {int(crop(m)[A].sum())} ({100*crop(m)[A].mean():.1f}%) | DD mean {np.nanmean(dd2):.2f} min {np.nanmin(dd2):.2f} p5 {np.nanpercentile(dd2,5):.2f} max {np.nanmax(dd2):.2f} zero share {np.mean(dd2==0):.3f} | dist mean {pa.mean():.0f} max {pa.max():.0f}')

# points
d = gdal.OpenEx(CG, gdal.OF_VECTOR | gdal.OF_READONLY); l = d.GetLayerByName('shbdh_Clip')
s0 = l.GetSpatialRef().Clone(); s0.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER); ct = osr.CoordinateTransformation(s0, UTM)
pts = [(f.GetFID(), f.GetGeometryRef().GetX(), f.GetGeometryRef().GetY()) for f in l]
P = pd.DataFrame(pts, columns=['fid', 'lon', 'lat']); xy = np.array(ct.TransformPoints(P[['lon', 'lat']].values.tolist()))[:, :2]
P['x'], P['y'] = xy[:, 0], xy[:, 1]; P['col'] = np.floor((P.x - XMIN) / RES).astype(int); P['row'] = np.floor((YMAX - P.y) / RES).astype(int)
print('rows', len(P), 'unique cells', P.groupby(['row', 'col']).ngroups, P.groupby(['row', 'col']).size().value_counts().to_dict())
T_ = cKDTree(xy); dist = T_.query(xy, k=2)[0][:, 1]; print('nearest neighbour m: quantiles', np.round(np.percentile(dist, [0, 5, 25, 50, 75, 95, 100]), 1), 'within 30', int((dist <= 30).sum()), 'within 90', int((dist <= 90).sum()))
pa = T_.query_pairs(1.0); print('pairs within 1 m', len(pa))
yy, xx = np.where(A); cx = XMIN + (xx + .5) * RES; cy = YMAX - (yy + .5) * RES; dl = T_.query(np.column_stack([cx, cy]))[0]
for B in (100, 150, 200, 250, 300, 400, 500): print('buffer', B, 'eligible share of AOI', round(float(np.mean(dl >= B)), 3))
print('elev of landslide vs AOI', np.nanpercentile(crop(dem)[P.row, P.col], [5, 50, 95]), np.nanpercentile(crop(dem)[A], [5, 50, 95]))
for f, n in [(os.path.join(L, 'Road.shp'), None), (LG, 'Road')]:
    d = gdal.OpenEx(f, gdal.OF_VECTOR | gdal.OF_READONLY); l = d.GetLayerByName(n) if n else d.GetLayer(0); dfn = l.GetLayerDefn()
    names = [dfn.GetFieldDefn(i).GetName() for i in range(dfn.GetFieldCount())]; print(f, n, names)
    for k in ('fclass', 'highway', 'type', 'ROADTYPE', 'Type', 'road_type'):
        if k in names:
            print(k, pd.Series([x.GetField(k) for x in l]).value_counts().head(15).to_dict()); l.ResetReading()
