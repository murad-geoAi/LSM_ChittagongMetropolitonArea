"""One small map panel in the style of the authors' factor maps, shared by Figs 4, 5, 8, 12 and 14."""
from arcstyle import *
import sys; sys.path.insert(0, os.path.join(REPO, 'code', 'analysis')); import lsm_core as lc
X0, Y0, FX, FY = 366650, 2467000, 16700, 22300
RATIO = FY/FX
_b = {}
def panel(ax, letter=None, z='topo13', fs=4.2, lfs=14, bar=True, step=2/60, roads=0.25, sides='tblr', rosesize=2350, outl=0.35, cfs=2.0, tick=1.3, ln=(0.035, 0.985)):
    if z not in _b: _b[z] = utm_basemap(z, 0.6, roads)
    a, e = _b[z]; ax.imshow(a, extent=e, interpolation='lanczos', zorder=0); ax.set_xlim(X0, X0+FX); ax.set_ylim(Y0, Y0+FY)
    global _o
    if '_o' not in globals(): globals()['_o'] = outline()
    draw(ax, _o, fc='none', ec='k', lw=outl, zorder=5)
    rose(ax, X0+FX-1300, Y0+FY-1450, rosesize)
    if bar: scalebar(ax, X0+FX-(8900 if fs < 5 else 7700), Y0+900, 5000, (0, 1.25, 2.5, 5), 8, fs*0.86)
    credit(ax, cfs); frame(ax, U2LL, LL2U, step, 0.5/60, fs, tick, 0.8, sides)
    if letter: ax.text(*ln, letter, transform=ax.transAxes, fontsize=lfs, family='Segoe UI', va='top', ha='left', zorder=18)
def grid(): return pd.read_csv(os.path.join(DS, 'tables', 'prediction_grid.csv'), encoding='utf-8-sig')
def pred():
    p = pd.read_csv(os.path.join(REV, 'tables', 'grid_predictions_94022cells.csv')); g = grid(); assert (p.row.values == g.row.values).all() and (p.col.values == g.col.values).all(); return p
SUSC = ['#38A0D0', '#A9CFAC', '#F2FA7E', '#FBA24A', '#F02B1D']; SNAME = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
