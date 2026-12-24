"""Layout elements that follow the authors' ArcGIS Pro maps: Esri basemap, degree-minute frame on four sides,
compass rose, stepped scale bar, legend inside the frame. Maps are drawn in WGS 84 / UTM 46N."""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.patches import Rectangle, Polygon, PathPatch
from matplotlib.path import Path
from PIL import Image
from osgeo import gdal, osr
gdal.UseExceptions()
H = os.path.dirname(os.path.abspath(__file__)); BM = os.path.join(H, 'basemap'); REPO = os.path.dirname(os.path.dirname(H)); FIG = os.path.join(REPO, 'paper_figures')
REV = os.path.join(REPO, 'results'); DATA = os.environ.get('LSM_DATA', os.path.join(REPO, 'data'))   # see data/README.md
DS = os.path.join(DATA, 'dataset'); GIS = os.path.join(DATA, 'boundaries')
CM = 1/2.54
plt.rcParams.update({'font.family': 'Tahoma', 'axes.linewidth': 0.5, 'pdf.fonttype': 42})
XMIN, YMAX, RES, NCOL, NROW = 372028.63, 2487868.04, 30.0, 309, 622
EXT = (XMIN, XMIN+NCOL*RES, YMAX-NROW*RES, YMAX)
def _sr(e):
    s = osr.SpatialReference(); s.ImportFromEPSG(e); s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER); return s
def trans(a, b):
    t = osr.CoordinateTransformation(_sr(a), _sr(b))
    return lambda x, y: np.array(t.TransformPoints(np.c_[np.ravel(x), np.ravel(y)].tolist()))[:, :2]
LL2U, U2LL, LL2M, M2LL = trans(4326, 32646), trans(32646, 4326), trans(4326, 3857), trans(3857, 4326)

def read_rgb(p):
    d = gdal.Open(p); g = d.GetGeoTransform(); a = np.moveaxis(d.ReadAsArray(), 0, -1)
    return a.astype(float)/255, (g[0], g[0]+a.shape[1]*g[1], g[3]+a.shape[0]*g[5], g[3])
def utm_basemap(z='topo14', shade=0.55, fade=0.0):
    """Esri World Topographic Map toned with Esri World Hillshade, warped to UTM 46N."""
    out = []
    for n in (z, 'hs14'):
        o = f'/vsimem/{n}.tif'
        gdal.Warp(o, os.path.join(BM, n+'.tif'), dstSRS='EPSG:32646', xRes=8 if z == 'topo14' else 16, yRes=8 if z == 'topo14' else 16,
                  outputBounds=(365500, 2465800, 386500, 2491800), resampleAlg='cubic')
        out.append(read_rgb(o))
    (t, e), (h, _) = out; h = h[..., 0]; f = np.median(h)
    k = np.clip(1+shade*(h-f)/f, 0.45, 1.06)[..., None]
    land = np.array([0.955, 0.950, 0.940]); wt = (t.min(-1, keepdims=True) > 0.97)
    t = np.where(wt, land, t)
    sea = (t[..., 2]-t[..., 0] > 0.1)[..., None]
    a = np.where(sea, t, t*k); a = np.clip(a, 0, 1)
    return a*(1-fade)+fade, e

def dm(v):
    m = round(v*60, 3); d = int(m//60); r = m-60*d; mi = int(r); s = int(round((r-mi)*60))
    return f"{d}°"+(f"{mi}'" if (mi or s) else '')+(f'{s}"' if s else '')
def frame(ax, inv, fwd, step=2/60, minor=0.5/60, fs=5, tick=2.0, pad=1.2, sides='tblr'):
    """Graticule ticks computed on every edge, labels in degrees and minutes as in ArcGIS Pro."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); ax.set_xticks([]); ax.set_yticks([])
    fig = ax.figure; w, h = ax.get_position().width*fig.get_figwidth()*72, ax.get_position().height*fig.get_figheight()*72
    ux, uy = (x1-x0)/w, (y1-y0)/h
    n = 400; gx = np.linspace(x0, x1, n); gy = np.linspace(y0, y1, n)
    for sd in 'tblr':
        if sd in 'tb': c = inv(gx, np.full(n, y1 if sd == 't' else y0))[:, 0]; g = gx
        else: c = inv(np.full(n, x0 if sd == 'l' else x1), gy)[:, 1]; g = gy
        for v in np.arange(np.ceil(c[0]/minor), np.floor(c[-1]/minor)+1)*minor:
            p = np.interp(v, c, g); maj = abs(v/step-round(v/step)) < 1e-6; L = tick*(1.7 if maj else 1)
            lab = maj and sd in sides
            if sd in 'tb':
                s, Y = (1, y1) if sd == 't' else (-1, y0)
                ax.plot([p, p], [Y, Y+s*L*uy], color='k', lw=0.35, clip_on=False, zorder=20)
                if lab and x0+0.04*(x1-x0) < p < x1-0.04*(x1-x0): ax.text(p, Y+s*(L+pad)*uy, dm(v), fontsize=fs, ha='center', va='bottom' if s > 0 else 'top')
            else:
                s, X = (1, x1) if sd == 'r' else (-1, x0)
                ax.plot([X, X+s*L*ux], [p, p], color='k', lw=0.35, clip_on=False, zorder=20)
                if lab and y0+0.03*(y1-y0) < p < y1-0.03*(y1-y0): ax.text(X+s*(L+pad)*ux, p, dm(v), fontsize=fs, rotation=90, ha='left' if s > 0 else 'right', va='center')
    for s in ax.spines.values(): s.set_linewidth(0.6); s.set_zorder(21)
_rose = None
def rose(ax, cx, cy, size):
    global _rose
    if _rose is None: _rose = np.asarray(Image.open(os.path.join(BM, 'compass_rose.png')).resize((760, 782), Image.LANCZOS))
    x, y = ax.get_xlim(), ax.get_ylim(); w = size; h = size*782/760
    ax.imshow(_rose, extent=(cx-w/2, cx+w/2, cy-h/2, cy+h/2), zorder=15, interpolation='antialiased'); ax.set_xlim(x); ax.set_ylim(y); ax.set_aspect('equal')
def arrow_n(ax, cx, y, h, fs):
    w = h*0.27
    ax.add_patch(Polygon([(cx, y+h), (cx-w, y), (cx, y+0.28*h)], fc='k', ec='k', lw=0.6, zorder=15, joinstyle='miter'))
    ax.add_patch(Polygon([(cx, y+h), (cx+w, y), (cx, y+0.28*h)], fc='w', ec='k', lw=0.6, zorder=15, joinstyle='miter'))
    ax.text(cx, y+h*1.06, 'N', fontsize=fs, ha='center', va='bottom', family='Arial', zorder=15)
def scalebar(ax, x, y, L=5000, labels=(0, 1.25, 2.5, 5), nminor=8, fs=5, h=None):
    y0, y1 = ax.get_ylim(); h = h or 0.006*(y1-y0); k = dict(color='k', lw=0.5, zorder=15)
    ax.plot([x, x+L], [y, y], **k)
    for i in range(nminor+1):
        km = L/1000*i/nminor; ax.plot([x+km*1000]*2, [y, y+h*(1.6 if any(abs(km-l) < 1e-6 for l in labels) else 0.8)], **k)
    for l in labels[:-1]: ax.text(x+l*1000, y+2.2*h, f'{l:g}', fontsize=fs, ha='center', va='bottom', family='Arial', zorder=15)
    t = ax.text(x+L, y+2.2*h, f'{labels[-1]:g}', fontsize=fs, ha='center', va='bottom', family='Arial', zorder=15)
    ax.annotate(' Kilometers', xy=(1, 0), xycoords=t, fontsize=fs, ha='left', va='bottom', family='Arial', zorder=15)
def legend(ax, title, items, x, y, fs=5, tfs=5.6, dy=None, sw=None, sh=None, gap=0.012, edge=None):
    """items = [(colour, text)], drawn upwards from the lower left corner given in axes fractions."""
    n = len(items)
    for i, (c, t) in enumerate(items):
        yy = y+(n-1-i)*dy
        ax.add_patch(Rectangle((x, yy), sw, sh, transform=ax.transAxes, fc=c, ec=edge or 'none', lw=0.2, zorder=16))
        ax.text(x+sw+gap, yy+sh/2, t, transform=ax.transAxes, fontsize=fs, va='center', ha='left', zorder=16)
    ax.text(x, y+n*dy-0.1*dy, title, transform=ax.transAxes, fontsize=tfs, fontweight='bold', va='bottom', ha='left', zorder=16)
def credit(ax, fs=2.6, txt='Esri, HERE, Garmin, USGS, NGA, NASA, METI, OpenStreetMap contributors', **k):
    ax.text(0.99, 0.008, txt, transform=ax.transAxes, fontsize=fs, ha='right', va='bottom', color='0.25', zorder=15, **k)

def geoms(path, fwd, tol=0, where=None):
    import geopandas as gpd
    g = gpd.read_file(path)
    if where is not None: g = g[where(g)]
    P = []
    for q in g.geometry:
        if tol: q = q.simplify(tol)
        for p in getattr(q, 'geoms', [q]):
            if p.is_empty: continue
            v, c = [], []
            for r in [p.exterior, *p.interiors]:
                xy = fwd(*np.array(r.coords)[:, :2].T); v.append(xy); c += [Path.MOVETO]+[Path.LINETO]*(len(xy)-2)+[Path.CLOSEPOLY]
            P.append(Path(np.vstack(v), c))
    return P
def draw(ax, paths, **k):
    for p in paths: ax.add_patch(PathPatch(p, **k))
AOI_OUT = os.path.join(GIS, 'AOI_boundary_EPSG4326.geojson')
def outline():
    import geopandas as gpd
    from shapely.ops import unary_union
    u = unary_union([g.buffer(1e-6) for g in gpd.read_file(AOI_OUT).geometry]); P = []
    for p in getattr(u, 'geoms', [u]):
        if p.area > 1e-7: P.append(Path(LL2U(*np.array(p.exterior.coords)[:, :2].T)))
    return P
def to_grid(r, c, v):
    a = np.full((NROW, NCOL), np.nan); a[np.asarray(r, int), np.asarray(c, int)] = v; return a
def classed(ax, A, breaks, cols, **k):
    """breaks = inner breaks; value <= break falls in the lower class (ArcGIS convention)."""
    C = np.full(A.shape, np.nan); m = np.isfinite(A); C[m] = np.searchsorted(breaks, A[m], side='left')
    ax.imshow(C, extent=EXT, cmap=mc.ListedColormap(cols), vmin=-0.5, vmax=len(cols)-0.5, interpolation='nearest', zorder=3, **k)
def points(): 
    d = pd.read_csv(os.path.join(DATA, 'modelling_table_qc119.csv')); a = pd.read_csv(os.path.join(DATA, 'modelling_table_151_with_attributes.csv'))
    e = a[(a.label == 1) & (a.qc_class != 'documented')]; L, N = d[d.label == 1], d[d.label == 0]
    assert (len(L), len(N), len(e)) == (119, 151, 32); return L, N, e
def save(fig, name, dpi=450):
    fig.savefig(os.path.join(FIG, name+'.png'), dpi=dpi); plt.close(fig)
    im = Image.open(os.path.join(FIG, name+'.png')).convert('RGB'); im.save(os.path.join(FIG, name+'.png'), dpi=(dpi, dpi), optimize=True)
    print(name, im.size, os.path.getsize(os.path.join(FIG, name+'.png'))//1024, 'KB')
