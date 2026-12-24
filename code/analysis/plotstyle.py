"""Shared publication style + map helpers (Arial-like sans, 8 pt, Okabe-Ito palette)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Rectangle

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0, 'savefig.dpi': 600,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
    'axes.spines.right': False, 'legend.frameon': False, 'figure.dpi': 150,
})

# Okabe-Ito colour-blind-safe palette
MODEL_COLORS = {'BLR': '#0072B2', 'GPC': '#D55E00', 'LR-L2': '#009E73', 'RF': '#555555',
                'RF-cal-sig': '#CC79A7', 'RF-cal-iso': '#E69F00', 'GPC-ARD': '#56B4E9'}
MODEL_LABELS = {'BLR': 'BLR', 'GPC': 'GPC', 'LR-L2': 'LR-L2', 'RF': 'RF', 'RF-cal-sig': 'RF-cal (Platt)',
                'RF-cal-iso': 'RF-cal (isotonic)', 'GPC-ARD': 'GPC-ARD'}
TIER_COLORS = ['#1a9850', '#a6d96a', '#fee08b', '#fc8d59', '#d73027']  # diverging green-red (CVD-checked lightness ramp)
TIER_COLORS = ['#ffffcc', '#a1dab4', '#41b6c4', '#2c7fb8', '#253494']  # sequential YlGnBu (colour-blind safe)
TIER_NAMES = ['Very low', 'Low', 'Moderate', 'High', 'Very high']
MM = 1 / 25.4


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=600 if ext == 'png' else None,
                    bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def panel_letter(ax, s, x=-0.02, y=1.01, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right', **kw)


# ----------------------------------------------------------------------------- map helpers
XMIN, YMAX, RES, NCOL, NROW = 372028.63, 2487868.04, 30.0, 309, 622


def grid_to_array(rows, cols, values, fill=np.nan):
    a = np.full((NROW, NCOL), fill, dtype=float)
    a[np.asarray(rows, int), np.asarray(cols, int)] = values
    return a


EXTENT = (XMIN, XMIN + NCOL * RES, YMAX - NROW * RES, YMAX)


def lonlat_ticks(ax, lon_step=0.02, lat_step=0.04, labels_left=True, labels_bottom=True):
    from pyproj import Transformer
    to_utm = Transformer.from_crs(4326, 32646, always_xy=True)
    to_ll = Transformer.from_crs(32646, 4326, always_xy=True)
    x0, x1, y0, y1 = EXTENT
    if ax.get_position().width * ax.figure.get_figwidth() < 1.5:  # narrow panel: fewer labels
        lon_step = 0.04
    lon0, lat0 = to_ll.transform(x0, y0); lon1, lat1 = to_ll.transform(x1, y1)
    lons = np.arange(np.ceil(lon0 / lon_step) * lon_step, lon1, lon_step)
    lats = np.arange(np.ceil(lat0 / lat_step) * lat_step, lat1, lat_step)
    xt = [to_utm.transform(l, (lat0 + lat1) / 2)[0] for l in lons]
    yt = [to_utm.transform((lon0 + lon1) / 2, l)[1] for l in lats]
    keep = [i for i, x in enumerate(xt) if x0 + 0.12 * (x1 - x0) < x < x1 - 0.12 * (x1 - x0)]  # avoid edge labels colliding
    lons = lons[keep]; xt = [xt[i] for i in keep]
    ax.set_xticks(xt); ax.set_yticks(yt)
    ax.set_xticklabels([f'{l:.2f}°E' for l in lons] if labels_bottom else [])
    ax.set_yticklabels([f'{l:.2f}°N' for l in lats] if labels_left else [], rotation=90, va='center')
    ax.tick_params(direction='in', length=2, pad=1.5, labelsize=6)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.5)


def north_arrow(ax, x=0.88, y=0.90, size=0.07):
    ax.annotate('', xy=(x, y + size), xytext=(x, y), xycoords='axes fraction',
                arrowprops=dict(facecolor='black', edgecolor='black', width=1.6, headwidth=5, headlength=5))
    ax.text(x, y + size + 0.012, 'N', transform=ax.transAxes, ha='center', va='bottom', fontsize=7, fontweight='bold')


def scale_bar(ax, length_m=2000, x=0.06, y=0.03, label=None):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    X = x0 + x * (x1 - x0); Y = y0 + y * (y1 - y0); h = 0.008 * (y1 - y0)
    half = length_m / 2
    ax.add_patch(Rectangle((X, Y), half, h, facecolor='black', edgecolor='black', lw=0.4, zorder=10))
    ax.add_patch(Rectangle((X + half, Y), half, h, facecolor='white', edgecolor='black', lw=0.4, zorder=10))
    ax.text(X, Y + 1.6 * h, '0', fontsize=6, ha='center', va='bottom', zorder=10)
    ax.text(X + length_m, Y + 1.6 * h, label or f'{length_m / 1000:g} km', fontsize=6, ha='center', va='bottom', zorder=10)


def aoi_outline(path):
    import geopandas as gpd
    g = gpd.read_file(path).to_crs(32646)
    return g.dissolve().boundary


def draw_outline(ax, outline, lw=0.5, color='black'):
    outline.plot(ax=ax, color=color, linewidth=lw, zorder=5)


def hillshade(z, az=315, alt=45, res=30.0):
    z = np.where(np.isfinite(z), z, np.nanmean(z))
    gy, gx = np.gradient(z, res)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    azr = np.deg2rad(360 - az + 90); altr = np.deg2rad(alt)
    hs = np.sin(altr) * np.cos(slope) + np.cos(altr) * np.sin(slope) * np.cos(azr - aspect)
    return np.clip(hs, 0, 1)
