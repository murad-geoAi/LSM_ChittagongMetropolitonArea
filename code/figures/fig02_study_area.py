"""Study area: Bangladesh -> Chattogram district -> study area with elevation, landslides, excluded records and non-landslide points."""
from arcstyle import *
from matplotlib.patches import ConnectionPatch
from matplotlib.lines import Line2D
W, Hh = 16.5, 12.8
fig = plt.figure(figsize=(W*CM, Hh*CM))
def A(x, y, w, h): return fig.add_axes([x/W, y/Hh, w/W, h/Hh])
yb, ht = 0.45, 11.9; lw_ = 6.2; hh = (ht-0.3)/2
ab, ad = A(0.08, yb+hh+0.3, lw_, hh), A(0.08, yb, lw_, hh); xm, wm = 6.95, 9.0; am = A(xm, yb, wm, ht)
def view(ax, c, half_h, w, h):
    ax.set_xlim(c[0]-half_h*w/h, c[0]+half_h*w/h); ax.set_ylim(c[1]-half_h, c[1]+half_h); ax.set_xticks([]); ax.set_yticks([])
# --- Bangladesh
bd = lambda f: geoms(os.path.join(GIS, 'BD_Dist.shp'), LL2M, 0.004, f)
isc = lambda g: g.ADM2_EN.str.contains('Chittagong|Chattogram', regex=True) & ~g.ADM2_EN.str.contains('Hill')
a, e = read_rgb(os.path.join(BM, 'bd8.tif')); ab.imshow(a, extent=e, interpolation='lanczos')
draw(ab, bd(lambda g: ~isc(g)), fc='#D3FFBE', ec='k', lw=0.3); draw(ab, bd(isc), fc='#F0CBE8', ec='k', lw=0.3)
view(ab, LL2M([90.35], [23.62])[0], 372000, lw_, hh)
ab.text(0.965, 0.90, 'Bangladesh', transform=ab.transAxes, family='Impact', fontsize=13, ha='right', va='center', zorder=9)
# --- district
a, e = read_rgb(os.path.join(BM, 'dist10.tif')); ad.imshow(a, extent=e, interpolation='lanczos')
ctg = geoms(os.path.join(GIS, 'Chittagong.shp'), LL2M, 0.0008); draw(ad, ctg, fc='#F0CBE8', ec='k', lw=0.35)
draw(ad, geoms(AOI_SHP, LL2M), fc='#FFFFBE', ec='k', lw=0.2)
view(ad, LL2M([91.72], [22.43])[0], 73000, lw_, hh)
ad.text(0.05, 0.10, 'Chattogram', transform=ad.transAxes, family='Impact', fontsize=11.5, ha='left', va='center', zorder=9)
# --- study area
L, N, E = points()
fy = 21400; fx = fy*wm/ht; X0, Y0 = 365950, 2467900
b, be = utm_basemap('topo14', 0.55); am.imshow(b, extent=be, interpolation='lanczos', zorder=0)
am.set_xlim(X0, X0+fx); am.set_ylim(Y0, Y0+fy)
g = pd.read_csv(os.path.join(DS, 'tables', 'prediction_grid.csv'), encoding='utf-8-sig'); z = to_grid(g.row, g.col, g.elevation_m); m = np.isfinite(z)
zz = np.where(m, z, np.nanmean(z)); gy, gx = np.gradient(zz, RES); s = np.arctan(2.2*np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
hs = np.sin(np.pi/4)*np.cos(s)+np.cos(np.pi/4)*np.sin(s)*np.cos(np.deg2rad(135)-asp)
cm = mc.LinearSegmentedColormap.from_list('e', ['#5E9C6B', '#A9C98A', '#F2EDB4', '#E3B778', '#B06F45', '#8A4B3C', '#F2ECEA'])
rgb = cm((z-np.nanmin(z))/(np.nanmax(z)-np.nanmin(z)))[..., :3]*np.clip(0.42+0.80*hs, 0, 1.05)[..., None]
am.imshow(np.dstack([np.clip(rgb, 0, 1), m.astype(float)]), extent=EXT, interpolation='nearest', zorder=3)
draw(am, geoms(AOI_SHP, LL2U), fc='none', ec='#333333', lw=0.35, zorder=4); draw(am, outline(), fc='none', ec='k', lw=0.75, zorder=5)
kN = dict(marker='s', s=5, c='w', edgecolors='k', linewidths=0.4); kE = dict(marker='o', s=11, facecolors='none', edgecolors='#0026B3', linewidths=0.75); kL = dict(marker='o', s=9, c='#E60000', edgecolors='k', linewidths=0.35)
am.scatter(N.x_utm, N.y_utm, zorder=6, **kN); am.scatter(E.x_utm, E.y_utm, zorder=7, **kE); am.scatter(L.x_utm, L.y_utm, zorder=8, **kL)
am.set_xlim(X0, X0+fx); am.set_ylim(Y0, Y0+fy); frame(am, U2LL, LL2U, step=1.5/60, minor=0.5/60, fs=6, tick=2.0)
arrow_n(am, X0+1900, Y0+15200, 1900, 13)
scalebar(am, X0+650, Y0+780, 4000, (0, 1, 2, 4), 4, 6)
# legend
lx, ly, lw, lh = 0.035, 0.092, 0.405, 0.258
am.add_patch(Rectangle((lx, ly), lw, lh, transform=am.transAxes, fc='w', ec='k', lw=0.5, zorder=14))
T = dict(transform=am.transAxes, zorder=16, va='center'); y = ly+lh-0.022
am.text(lx+0.018, y, 'Legend', fontsize=7, fontweight='bold', **T)
for i, (kk, t) in enumerate([(kL, 'Landslide Inventory (119)'), (kE, 'Excluded Records (32)'), (kN, 'Non-landslide Points (151)')]):
    yy = y-0.027*(i+1); am.scatter([lx+0.035], [yy], transform=am.transAxes, zorder=16, **kk); am.text(lx+0.068, yy, t, fontsize=6, **T)
yy = y-0.027*4; am.add_patch(Rectangle((lx+0.018, yy-0.008), 0.034, 0.016, transform=am.transAxes, fc='none', ec='k', lw=0.75, zorder=16)); am.text(lx+0.068, yy, 'Study Area (84.6 km²)', fontsize=6, **T)
yy -= 0.028; am.text(lx+0.018, yy, 'Elevation (m)', fontsize=6, fontweight='bold', **T)
bx = am.inset_axes([lx+0.018, ly+0.014, 0.034, yy-0.014-ly-0.014], zorder=17); bx.imshow(np.linspace(1, 0, 200)[:, None], cmap=cm, aspect='auto'); bx.set_xticks([]); bx.set_yticks([]); [q.set_linewidth(0.3) for q in bx.spines.values()]
am.text(lx+0.068, yy-0.022, f'High : {np.nanmax(z):.0f}', fontsize=6, **T); am.text(lx+0.068, ly+0.021, f'Low : {np.nanmin(z):.0f}', fontsize=6, **T)
for ax in (ab, ad, am): credit(ax, 2.7)
# extent boxes and leader lines
def box(ax, x0, x1, y0, y1): ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fc='none', ec='#E60000', lw=0.9, zorder=8))
x, yv = ad.get_xlim(), ad.get_ylim(); box(ab, *x, *yv)
cn = lambda axA, pA, axB, pB: fig.add_artist(ConnectionPatch(pA, pB, 'data', 'axes fraction', axesA=axA, axesB=axB, color='k', lw=0.45, zorder=30))
cn(ab, (x[0], yv[0]), ad, (0, 1)); cn(ab, (x[1], yv[0]), ad, (1, 1))
ll = U2LL([X0, X0+fx, X0, X0+fx], [Y0, Y0, Y0+fy, Y0+fy]); mm = LL2M(ll[:, 0], ll[:, 1]); q = (mm[:, 0].min(), mm[:, 0].max(), mm[:, 1].min(), mm[:, 1].max())
box(ad, *q); cn(ad, (q[1], q[3]), am, (0, 1)); cn(ad, (q[1], q[2]), am, (0, 0))
save(fig, 'Figure_02')
