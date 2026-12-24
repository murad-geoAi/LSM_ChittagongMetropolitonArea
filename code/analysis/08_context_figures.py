"""08 Context figures: study area + inventory, spatial-fold block map, retained-factor panel, inventory descriptives."""
import os, json
import numpy as np, pandas as pd, rasterio
import lsm_core as lc
from common import *
import plotstyle as ps
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R = {}
df, lmap = load_primary('qc119')
a151, _ = load_primary('all151')
exc = a151[(a151.label == 1) & (a151.qc_class != 'documented')]
cfg = predictor_config()
outline = ps.aoi_outline(AOI)
with rasterio.open(STACK) as src:
    S = src.read().astype(float); S[S == src.nodata] = np.nan; names = list(src.descriptions)
    assert abs(src.transform.c - ps.XMIN) < 0.01 and abs(src.transform.f - ps.YMAX) < 0.01
B = {n: S[i] for i, n in enumerate(names)}
mask = np.isfinite(B['elevation_m'])

def basemap(ax, left=True, bottom=True, arrow=True, bar=True, lw=0.4):
    ps.lonlat_ticks(ax, labels_left=left, labels_bottom=bottom); ps.draw_outline(ax, outline, lw=lw)
    if arrow: ps.north_arrow(ax, x=0.85, y=0.88)
    if bar: ps.scale_bar(ax, 2000)

# ---------------- study area / inventory
hs = ps.hillshade(B['elevation_m']); hs[~mask] = np.nan
fig, ax = plt.subplots(figsize=(88 * ps.MM, 150 * ps.MM))
ax.imshow(hs, extent=ps.EXTENT, cmap='gray', vmin=0.2, vmax=1.0, interpolation='bilinear')
el = ax.imshow(B['elevation_m'], extent=ps.EXTENT, cmap='terrain', alpha=0.45, vmin=0, vmax=np.nanpercentile(B['elevation_m'], 99.5))
ax.scatter(exc.x_utm, exc.y_utm, s=9, facecolors='none', edgecolors='#666666', linewidths=0.6, zorder=6, marker='o')
ax.scatter(df[df.label == 0].x_utm, df[df.label == 0].y_utm, s=4, c='white', edgecolors='black', linewidths=0.3, marker='s', zorder=6)
ax.scatter(df[df.label == 1].x_utm, df[df.label == 1].y_utm, s=8, c='#D55E00', edgecolors='black', linewidths=0.3, marker='^', zorder=7)
basemap(ax)
cax = ax.inset_axes([0.05, -0.15, 0.9, 0.018]); cb = fig.colorbar(el, cax=cax, orientation='horizontal')
cb.set_label(f'Elevation (m; color scale truncated at {np.nanpercentile(B["elevation_m"], 99.5):.0f} m)', fontsize=6.5); cb.ax.tick_params(labelsize=6)
ax.legend(handles=[Line2D([], [], marker='^', ls='', mfc='#D55E00', mec='black', mew=0.3, ms=4, label='Documented landslide (n = 119)'),
                   Line2D([], [], marker='o', ls='', mfc='none', mec='#666666', ms=4, label='Excluded, positional QC (n = 32)'),
                   Line2D([], [], marker='s', ls='', mfc='white', mec='black', mew=0.3, ms=3, label='Non-landslide (n = 151)'),
                   Line2D([], [], color='black', lw=0.6, label='Study area (17 units)')],
          loc='upper center', bbox_to_anchor=(0.5, -0.035), ncol=2, fontsize=5.5, frameon=False)
ps.save(fig, 'Fig_study_area_inventory')

# ---------------- fold map with 2 km blocks
sp = json.load(open(os.path.join(DS, 'tables', '_sampling_params.json')))
b2f = {int(k): v for k, v in sp['block_to_fold'].items()}
rr, cc = np.where(mask)
xc = ps.XMIN + (cc + 0.5) * 30; yc = ps.YMAX - (rr + 0.5) * 30
blk = np.floor((xc - ps.XMIN) / 2000).astype(int) * 1000 + np.floor((ps.YMAX - yc) / 2000).astype(int)
fo = np.array([b2f.get(b, 0) for b in blk], float); fo[fo == 0] = np.nan
FA = np.full(mask.shape, np.nan); FA[rr, cc] = fo
FCOL = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#CC79A7']
fig, ax = plt.subplots(figsize=(88 * ps.MM, 150 * ps.MM))
ax.imshow(FA, extent=ps.EXTENT, cmap=mcolors.ListedColormap(FCOL), vmin=0.5, vmax=5.5, alpha=0.75, interpolation='nearest')
x0, x1, y0, y1 = ps.EXTENT
for gx in np.arange(ps.XMIN, x1 + 1, 2000): ax.axvline(gx, color='#666666', lw=0.3, zorder=3)
for gy in np.arange(ps.YMAX, y0 - 1, -2000): ax.axhline(gy, color='#666666', lw=0.3, zorder=3)
ax.scatter(df[df.label == 0].x_utm, df[df.label == 0].y_utm, s=4, c='white', edgecolors='black', linewidths=0.3, marker='s', zorder=6)
ax.scatter(df[df.label == 1].x_utm, df[df.label == 1].y_utm, s=7, c='black', marker='^', linewidths=0, zorder=7)
basemap(ax)
comp = pd.read_csv(os.path.join(TAB, 'T_fold_composition.csv'))
h = [Patch(facecolor=FCOL[k - 1], alpha=0.75, label=f'Fold {k}: test {r.test_landslides} L / {r.test_nonlandslides} NL') for k, r in zip(comp.fold, comp.itertuples())]
h += [Line2D([], [], marker='^', ls='', mfc='black', mec='black', ms=4, label='Landslide (n = 119)'),
      Line2D([], [], marker='s', ls='', mfc='white', mec='black', mew=0.3, ms=3, label='Non-landslide (n = 151)'),
      Line2D([], [], color='#666666', lw=0.4, label='2 km block')]
ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.035), ncol=2, fontsize=5.5, frameon=False)
ps.save(fig, 'Fig_spatial_folds_blocks')

# ---------------- retained-factor panel
P = [('elevation_m', 'Elevation|m', 'gist_earth', None), ('slope_deg', 'Slope|degrees', 'YlOrBr', None),
     ('aspect_deg', 'Aspect|degrees from N', 'twilight', (0, 360)), ('curvature', 'Curvature|1/100 m (+ convex)', 'RdBu_r', 'sym'),
     ('spi_ln', 'SPI|ln index', 'viridis', None), ('twi_ln', 'TWI|ln index', 'Blues', None), ('ndvi', 'NDVI|index', 'Greens', None),
     ('precip_mm', 'Precipitation|mm, annual\n(unit as supplied)', 'PuBu', None), ('drainage_density_km_km2', 'Drainage density|km/km²', 'GnBu', None),
     ('dist_river_m', 'Dist. to river|m', 'cividis', None), ('dist_road_m', 'Dist. to road|m (log scale)', 'magma', 'log'),
     ('lulc_code', 'LULC|', None, 'cat'), ('soil_code', 'Soil texture|', None, 'cat')]
fig, axs = plt.subplots(2, 7, figsize=(174 * ps.MM, 112 * ps.MM))
axs = axs.ravel()
for i, (b, lab, cmap, opt) in enumerate(P):
    ax = axs[i]; A = B[b].copy(); A[~mask] = np.nan
    if opt == 'cat':
        codes = sorted(int(v) for v in np.unique(A[np.isfinite(A)]))
        nm = lc.LULC_NAMES if b == 'lulc_code' else lc.SOIL_NAMES
        pal = {1: '#0072B2', 2: '#009E73', 4: '#56B4E9', 5: '#F0E442', 7: '#D55E00', 8: '#999999', 11: '#E69F00'} if b == 'lulc_code' \
            else {4: '#E69F00', 6: '#CC79A7', 7: '#56B4E9'}
        cm = mcolors.ListedColormap([pal[c] for c in codes]); idx = np.full(A.shape, np.nan)
        for j, c in enumerate(codes): idx[A == c] = j
        ax.imshow(idx, extent=ps.EXTENT, cmap=cm, vmin=-0.5, vmax=len(codes) - 0.5, interpolation='nearest')
        ax.legend(handles=[Patch(facecolor=pal[c], label=nm[c]) for c in codes], loc='upper center', bbox_to_anchor=(0.5, -0.03),
                  fontsize=4.6, ncol=1, handlelength=0.8, handleheight=0.7, borderaxespad=0, labelspacing=0.15)
    else:
        kw = {}
        if opt == 'sym':
            v = np.nanpercentile(np.abs(A), 98); kw = dict(vmin=-v, vmax=v)
        elif opt == 'log':
            kw = dict(norm=mcolors.LogNorm(vmin=max(np.nanmin(A[A > 0]), 30), vmax=np.nanmax(A))); A = np.where(A < 30, 30, A)
        elif isinstance(opt, tuple):
            kw = dict(vmin=opt[0], vmax=opt[1])
        else:
            kw = dict(vmin=np.nanpercentile(A, 1), vmax=np.nanpercentile(A, 99))
        if b == 'aspect_deg': A = np.where(A < 0, np.nan, A)
        im = ax.imshow(A, extent=ps.EXTENT, cmap=cmap, interpolation='nearest', **kw)
        cax = ax.inset_axes([0.05, -0.06, 0.9, 0.025])
        cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
        if b == 'precip_mm' or b == 'elevation_m': cb.locator = plt.MaxNLocator(3); cb.update_ticks()
        if b != 'dist_road_m': cb.ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ttl, unit = lab.split('|')
    ax.text(0.5, 1.01, f'({"abcdefghijklm"[i]}) {ttl}', transform=ax.transAxes, fontsize=6, ha='center', va='bottom')
    if opt != 'cat': cb.set_label(unit, fontsize=5.6, labelpad=1)
    ps.draw_outline(ax, outline, lw=0.3)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.4)
ax = axs[13]; ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.axis('off')
ps.north_arrow(ax, x=0.5, y=0.6, size=0.1); ps.scale_bar(ax, 4000, x=0.1, y=0.42)
ax.text(0.5, 0.3, 'WGS 84 / UTM 46N\n30 m grid\nTRI not shown\n(removed, VIF > 5)', transform=ax.transAxes, ha='center', va='top', fontsize=5.2)
fig.subplots_adjust(wspace=0.08, hspace=0.36, top=0.97, bottom=0.10, left=0.01, right=0.99)
ps.save(fig, 'Fig_factor_maps_retained')

# ---------------- inventory descriptives
at = pd.read_csv(PRIMARY_CSV); at = at[at.label == 1]
fig, axs = plt.subplots(1, 3, figsize=(174 * ps.MM, 52 * ps.MM))
vc = at.fail_type.value_counts()
axs[0].bar(range(len(vc)), vc.values, color='#0072B2'); axs[0].set_xticks(range(len(vc))); axs[0].set_xticklabels(vc.index, rotation=30, ha='right')
for i, v in enumerate(vc.values): axs[0].text(i, v + 0.8, str(v), ha='center', fontsize=6)
axs[0].set_ylabel('Landslides (n)'); axs[0].set_xlabel('Failure type')
ar = at.area_m2.dropna()
axs[1].hist(ar, bins=np.logspace(np.log10(ar.min()), np.log10(ar.max()), 20), color='#009E73')
axs[1].set_xscale('log'); axs[1].axvline(900, color='#D55E00', ls='--', lw=0.8)
axs[1].text(950, axs[1].get_ylim()[1] * 0.92, '900 m² (one 30 m cell)', color='#D55E00', fontsize=6)
axs[1].set_xlabel('Mapped area (m²)'); axs[1].set_ylabel('Landslides (n)')
yr = at.year.dropna().astype(int).value_counts().sort_index()
axs[2].bar(yr.index, yr.values, color='#CC79A7', width=0.8); axs[2].set_xlabel('Year'); axs[2].set_ylabel('Landslides (n)')
axs[2].text(0.02, 0.97, f'{len(at) - at.year.notna().sum()} of {len(at)} without year', transform=axs[2].transAxes, va='top', fontsize=6)
for ax, l in zip(axs, ['(a)', '(b)', '(c)']): ps.panel_letter(ax, l)
fig.tight_layout(); ps.save(fig, 'Fig_inventory_descriptives')
R['inventory'] = dict(n=len(at), fail_type=vc.to_dict(), area_m2=dict(n=int(len(ar)), median=float(ar.median()), min=float(ar.min()),
                      max=float(ar.max()), share_lt_900=float((ar < 900).mean())),
                      year=dict(n_with_year=int(at.year.notna().sum()), min=int(at.year.min()), max=int(at.year.max()), counts=yr.to_dict()),
                      trigger=at.trigger.value_counts(dropna=False).to_dict(),
                      excluded=a151[a151.label == 1].qc_class.value_counts().to_dict())
save_part('08_context', R)
print('done 08')

