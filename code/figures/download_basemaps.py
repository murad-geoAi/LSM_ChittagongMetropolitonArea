import sys, os, math, io, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from osgeo import gdal, osr
gdal.UseExceptions()
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'basemap'); os.makedirs(W, exist_ok=True)
def dl(svc, z, x, y):
    u = f'https://services.arcgisonline.com/ArcGIS/rest/services/{svc}/MapServer/tile/{z}/{y}/{x}'
    for k in range(4):
        try: return Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=25).read())).convert('RGB')
        except Exception as e: err = e
    print('fail', u, err); return Image.new('RGB', (256, 256), 'white')
def mosaic(svc, name, z, lon0, lat0, lon1, lat1):
    n = 2**z; X = lambda l: (l+180)/360*n; Y = lambda a: (1-math.asinh(math.tan(math.radians(a)))/math.pi)/2*n
    x0, x1, y0, y1 = int(X(lon0)), int(X(lon1)), int(Y(lat1)), int(Y(lat0))
    J = [(x, y) for x in range(x0, x1+1) for y in range(y0, y1+1)]
    with ThreadPoolExecutor(8) as ex: T = list(ex.map(lambda t: dl(svc, z, *t), J))
    M = Image.new('RGB', ((x1-x0+1)*256, (y1-y0+1)*256))
    for (x, y), t in zip(J, T): M.paste(t.resize((256, 256)), ((x-x0)*256, (y-y0)*256))
    H = 20037508.342789244; s = 2*H/n/256; import numpy as np
    a = np.asarray(M); d = gdal.GetDriverByName('GTiff').Create(f'{W}/{name}.tif', a.shape[1], a.shape[0], 3)
    sr = osr.SpatialReference(); sr.ImportFromEPSG(3857); d.SetProjection(sr.ExportToWkt()); d.SetGeoTransform((-H+x0*256*s, s, 0, H-y0*256*s, 0, -s))
    for b in range(3): d.GetRasterBand(b+1).WriteArray(a[:, :, b])
    d = None; M.thumbnail((1100, 1100)); M.save(f'{W}/{name}_t.png'); print(name, len(J), a.shape)
C = (91.70, 22.29, 91.90, 22.525)
mosaic('World_Topo_Map', 'topo14', 14, *C)
mosaic('World_Topo_Map', 'topo13', 13, *C)
mosaic('Elevation/World_Hillshade', 'hs14', 14, *C)
mosaic('Canvas/World_Light_Gray_Base', 'gray13', 13, *C)
mosaic('World_Topo_Map', 'bd7', 7, 86.0, 19.8, 94.6, 27.4)
mosaic('World_Topo_Map', 'bd8', 8, 86.0, 19.8, 94.6, 27.4)
mosaic('World_Topo_Map', 'dist10', 10, 90.7, 21.6, 92.8, 23.3)
import json
for s in ('World_Topo_Map', 'Elevation/World_Hillshade'):
    print(s, json.load(urllib.request.urlopen(f'https://services.arcgisonline.com/ArcGIS/rest/services/{s}/MapServer?f=json', timeout=25)).get('copyrightText'))
