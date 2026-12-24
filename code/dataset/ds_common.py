"""Shared settings for the dataset build. Sources are opened read-only; outputs go to DS or WORK only."""
import os, json, math
os.environ['GDAL_PAM_ENABLED'] = 'NO'
import numpy as np
from osgeo import gdal, ogr, osr
gdal.UseExceptions(); ogr.UseExceptions()
gdal.SetConfigOption('GDAL_PAM_ENABLED', 'NO')
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, 'ds_work'); os.makedirs(WORK, exist_ok=True)
DATA = os.environ.get('LSM_DATA', os.path.join(HERE, '..', '..', 'data'))   # see data/README.md
DS = os.path.join(DATA, 'dataset')
for s in ['rasters', 'tables', 'qa', 'scripts', 'maps']:
    os.makedirs(os.path.join(DS, s), exist_ok=True)
RAW = os.environ.get('LSM_RAW', os.path.join(DATA, 'raw'))
L = os.path.join(RAW, 'landslide'); LG = os.path.join(L, 'landslide.gdb')
C = os.path.join(RAW, 'CMA_LSM'); CG = os.path.join(C, 'CMA_LSM.gdb'); F = os.path.join(C, 'Factors')
SEED = 20261108; ND = -9999.0
def gdbr(g, n): return f'OpenFileGDB:"{g}":{n}'
COMP = gdbr(LG, 'Factors_CompositeBand')
UTM = osr.SpatialReference(); UTM.ImportFromEPSG(32646); UTM.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
WGS = osr.SpatialReference(); WGS.ImportFromEPSG(4326); WGS.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
_c = gdal.OpenEx(COMP, gdal.OF_RASTER | gdal.OF_READONLY)
GT = _c.GetGeoTransform(); W = _c.RasterXSize; H = _c.RasterYSize; _c = None
XMIN, YMAX = GT[0], GT[3]; RES = 30.0; XMAX = XMIN + W * RES; YMIN = YMAX - H * RES
BOUNDS = (XMIN, YMIN, XMAX, YMAX)
def wkt(): return UTM.ExportToWkt()
def write_tif(path, arr, gt=GT, nd=ND, dtype=gdal.GDT_Float32, desc=None):
    h, w = arr.shape
    d = gdal.GetDriverByName('GTiff').Create(path, w, h, 1, dtype, ['COMPRESS=LZW', 'TILED=YES'])
    d.SetGeoTransform(gt); d.SetProjection(wkt()); b = d.GetRasterBand(1); b.SetNoDataValue(nd); b.WriteArray(arr)
    if desc: b.SetDescription(desc)
    d.FlushCache(); d = None
def read(path, band=1):
    d = gdal.OpenEx(path, gdal.OF_RASTER | gdal.OF_READONLY); b = d.GetRasterBand(band); a = b.ReadAsArray().astype('float64')
    nd = b.GetNoDataValue()
    if nd is not None and not math.isnan(nd): a[a == nd] = np.nan
    fl = b.GetMaskFlags()
    if not (fl & gdal.GMF_ALL_VALID) and not (fl & gdal.GMF_NODATA):
        a[b.GetMaskBand().ReadAsArray() == 0] = np.nan
    return a, d.GetGeoTransform()
def warp(src, dst, alg, bounds=BOUNDS, srcnd=None, dtype=gdal.GDT_Float32):
    if os.path.exists(dst): os.remove(dst)
    o = gdal.WarpOptions(format='GTiff', dstSRS='EPSG:32646', outputBounds=bounds, xRes=RES, yRes=RES, resampleAlg=alg, srcNodata=srcnd, dstNodata=ND, outputType=dtype, multithread=True, targetAlignedPixels=False)
    gdal.Warp(dst, src, options=o)
def aoi_union():
    d = gdal.OpenEx(os.path.join(C, 'AOI', 'AOI.shp'), gdal.OF_VECTOR | gdal.OF_READONLY); l = d.GetLayer(0)
    ct = osr.CoordinateTransformation(l.GetSpatialRef(), UTM); u = None
    l.GetSpatialRef().SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    s = l.GetSpatialRef().Clone(); s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER); ct = osr.CoordinateTransformation(s, UTM)
    for f in l:
        g = f.GetGeometryRef().Clone(); g.Transform(ct); u = g if u is None else u.Union(g)
    return u
def aoi_mask():
    mem = gdal.GetDriverByName('MEM').Create('', W, H, 1, gdal.GDT_Byte); mem.SetGeoTransform(GT); mem.SetProjection(wkt())
    v = gdal.GetDriverByName('MEM').Create('', 0, 0, 0, gdal.GDT_Unknown)
    l = v.CreateLayer('a', UTM, ogr.wkbMultiPolygon); f = ogr.Feature(l.GetLayerDefn()); f.SetGeometry(aoi_union()); l.CreateFeature(f)
    gdal.RasterizeLayer(mem, [1], l, burn_values=[1])
    return mem.GetRasterBand(1).ReadAsArray().astype(bool)
