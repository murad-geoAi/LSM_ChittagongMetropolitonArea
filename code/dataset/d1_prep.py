"""Stage 1: snapshot sources, warp the wide DEM onto an extended grid aligned to the master grid."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_common import *
snap = {}
targets = [os.path.join(L, 'landslide.gdb'), os.path.join(L, 'Extra.gdb'), CG, F, os.path.join(C, 'AOI')] + [os.path.join(L, f) for f in os.listdir(L) if f.lower().startswith(('road.', 'primaryroads.'))]
for t in targets:
    if os.path.isfile(t):
        s = os.stat(t); snap[t] = [s.st_size, s.st_mtime_ns]; continue
    for d, _, fs in os.walk(t):
        for f in fs:
            if f.endswith('.lock'): continue
            p = os.path.join(d, f); s = os.stat(p); snap[p] = [s.st_size, s.st_mtime_ns]
json.dump(snap, open(os.path.join(WORK, 'source_snapshot.json'), 'w')); print('snapshot', len(snap))
dem = gdbr(CG, 'DEM_Export_Clip')
d = gdal.OpenEx(dem, gdal.OF_RASTER | gdal.OF_READONLY); g = d.GetGeoTransform(); sr = d.GetProjectionRef(); nx, ny = d.RasterXSize, d.RasterYSize
s = osr.SpatialReference(); s.ImportFromWkt(sr); s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER); ct = osr.CoordinateTransformation(s, UTM)
c = np.array([[g[0], g[3]], [g[0] + nx * g[1], g[3]], [g[0], g[3] + ny * g[5]], [g[0] + nx * g[1], g[3] + ny * g[5]]]); p = np.array(ct.TransformPoints(c.tolist()))
x0 = XMIN + np.floor((p[:, 0].min() - XMIN) / RES) * RES; x1 = XMIN + np.ceil((p[:, 0].max() - XMIN) / RES) * RES
y0 = YMIN + np.floor((p[:, 1].min() - YMIN) / RES) * RES; y1 = YMIN + np.ceil((p[:, 1].max() - YMIN) / RES) * RES
ext = (x0, y0, x1, y1); json.dump(dict(ext=ext), open(os.path.join(WORK, 'ext.json'), 'w')); print('ext', ext, (x1 - x0) / RES, (y1 - y0) / RES, 'master', BOUNDS)
out = os.path.join(WORK, 'dem_ext.tif'); warp(dem, out, 'bilinear', bounds=ext)
a, _ = read(out); print('dem_ext', a.shape, 'valid', int(np.isfinite(a).sum()), np.nanmin(a), np.nanmax(a))
