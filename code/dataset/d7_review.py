"""Diagnostics beyond the gates, and maps for visual review. Descriptive only."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_common import *
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm
T = os.path.join(DS, 'tables'); MP = os.path.join(DS, 'maps')
d = gdal.OpenEx(os.path.join(DS, 'rasters', 'factor_stack_30m.tif'), gdal.OF_RASTER | gdal.OF_READONLY)
names = [d.GetRasterBand(i).GetDescription() for i in range(1, 15)]; B = {}
for i, n in enumerate(names, 1):
    a = d.GetRasterBand(i).ReadAsArray().astype('float64'); a[a == ND] = np.nan; B[n] = a
K = pd.read_csv(os.path.join(T, 'landslides_clean.csv')); M = pd.read_csv(os.path.join(T, 'modelling_table.csv')); N0 = M[M.label == 0]
A = aoi_mask()
print('slope at landslides: <1', int((K.slope_deg < 1).sum()), '<2', int((K.slope_deg < 2).sum()), '<3', int((K.slope_deg < 3).sum()), '<5', int((K.slope_deg < 5).sum()), 'median', round(K.slope_deg.median(), 2), 'AOI median', round(float(np.nanmedian(B['slope_deg'])), 2))
# max slope within a 90 m neighbourhood, because hill cuts are narrower than a 30 m cell
from scipy import ndimage
mx = ndimage.maximum_filter(np.nan_to_num(B['slope_deg']), size=5); print('landslides with max slope within 2 cells <5 deg', int((mx[K.row, K.col] < 5).sum()), '<10', int((mx[K.row, K.col] < 10).sum()))
rd = B['dist_road_m'][A]; print('road full: share 0 m', round(float(np.mean(rd == 0)), 3), '<=30', round(float(np.mean(rd <= 30)), 3), '<=60', round(float(np.mean(rd <= 60)), 3), 'p50,p90,p99', np.percentile(rd, [50, 90, 99]).round(0)); print('landslide road <=30', round(float(np.mean(K.dist_road_m <= 30)), 3), 'pct', K.dist_road_m.describe().round(1).to_dict())
xy = K[['x_utm', 'y_utm']].values; pr = cKDTree(xy).query_pairs(500)
tot = {}; cross = {}
for i, j in pr:
    dist = float(np.hypot(*(xy[i] - xy[j])))
    for R in (90, 200, 500):
        if dist <= R:
            tot[R] = tot.get(R, 0) + 1
            if K.spatial_fold[i] != K.spatial_fold[j]: cross[R] = cross.get(R, 0) + 1
print('landslide pairs in different folds', {R: f'{cross.get(R,0)} of {tot.get(R,0)}' for R in (90, 200, 500)})
print('LULC at landslides', K.lulc_code.value_counts().to_dict(), 'non-landslide', N0.lulc_code.value_counts().to_dict(), 'soil L', K.soil_code.value_counts().to_dict(), 'soil N', N0.soil_code.value_counts().to_dict())
print('cells per LULC AOI', {int(c): int((B['lulc_code'][A] == c).sum()) for c in np.unique(B['lulc_code'][A])})
ch = pd.read_csv(os.path.join(DS, 'qa', 'chirps_native_cells.csv')); print('CHIRPS native cells with data', len(ch))
ext = [XMIN, XMAX, YMIN, YMAX]
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']; SEQ = LinearSegmentedColormap.from_list('seq', ['#eaf2fb', '#a9cdf2', '#5b9ee6', '#2a78d6', '#184f96', '#0b2c58']); DIV = LinearSegmentedColormap.from_list('div', ['#b4501f', '#eb6834', '#efeee9', '#5b9ee6', '#184f96'])
LEG = {'lulc_code': {1: 'Water', 2: 'Trees', 4: 'Flooded veg.', 5: 'Crops', 7: 'Built area', 8: 'Barren', 11: 'Rangeland'}, 'soil_code': {4: 'Sandy loam', 6: 'Loam', 7: 'Clay loam'}}
TITLE = {'elevation_m': 'Elevation (m)', 'slope_deg': 'Slope (degrees)', 'aspect_deg': 'Aspect (degrees)', 'curvature': 'Curvature (1/100 m, + convex)', 'spi_ln': 'SPI (ln)', 'twi_ln': 'TWI (ln)', 'tri': 'TRI (m)', 'lulc_code': 'LULC class', 'ndvi': 'NDVI', 'precip_mm': 'Precipitation (mm/yr)', 'drainage_density_km_km2': 'Drainage density (km/km²)', 'dist_river_m': 'Distance to river (m)', 'dist_road_m': 'Distance to road (m)', 'soil_code': 'Soil texture class'}
def draw(ax, n):
    a = B[n]; ax.set_facecolor('#fcfcfb'); f = a[np.isfinite(a)]
    if n in LEG:
        v = np.unique(f); cmap = ListedColormap(CAT[:len(v)]); e = np.concatenate([v - .5, [v[-1] + .5]]); im = ax.imshow(a, extent=ext, cmap=cmap, norm=BoundaryNorm(e, cmap.N), interpolation='nearest')
        c = plt.colorbar(im, ax=ax, fraction=.06, pad=.02, ticks=(e[:-1] + e[1:]) / 2); c.ax.set_yticklabels([LEG[n][int(x)] for x in v], fontsize=7, color='#0b0b0b')
    else:
        lo, hi = np.percentile(f, [1, 99])
        if n == 'aspect_deg':
            im = ax.imshow(np.where(a < 0, np.nan, a), extent=ext, cmap='twilight', vmin=0, vmax=360, interpolation='nearest')
        elif n == 'curvature':
            m = max(abs(lo), abs(hi)); im = ax.imshow(a, extent=ext, cmap=DIV, norm=TwoSlopeNorm(0, -m, m), interpolation='nearest')
        else: im = ax.imshow(a, extent=ext, cmap=SEQ, vmin=lo, vmax=hi, interpolation='nearest')
        c = plt.colorbar(im, ax=ax, fraction=.06, pad=.02); c.ax.tick_params(labelsize=7, colors='#52514e')
    ax.set_title(TITLE[n], fontsize=9.5, color='#0b0b0b', loc='left'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#dddcd6')
for part, sub in (('A', names[:7]), ('B', names[7:])):
    fig, axs = plt.subplots(2, 4, figsize=(15, 13.2), dpi=90); axs = axs.ravel()
    for ax, n in zip(axs, sub): draw(ax, n)
    for ax in axs[len(sub):]: ax.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(MP, f'factors_panel_{part}.png'), facecolor='#fcfcfb'); plt.close(fig)
fig, axs = plt.subplots(1, 3, figsize=(14, 9.6), dpi=90)
base = np.where(np.isfinite(B['elevation_m']), B['elevation_m'], np.nan)
for ax, title in zip(axs, ['Landslides and non-landslides (primary set)', 'Terrain-matched set, replicate 1', 'Spatial folds']):
    ax.imshow(base, extent=ext, cmap=LinearSegmentedColormap.from_list('g', ['#f4f3ef', '#c3c2b7', '#6f6e68']), interpolation='nearest'); ax.set_title(title, fontsize=10, loc='left', color='#0b0b0b'); ax.set_xticks([]); ax.set_yticks([])
axs[0].scatter(N0.x_utm, N0.y_utm, s=16, c=CAT[0], edgecolors='#fcfcfb', linewidths=.5, label=f'Non-landslide ({len(N0)})'); axs[0].scatter(K.x_utm, K.y_utm, s=16, c=CAT[1], edgecolors='#fcfcfb', linewidths=.5, label=f'Landslide ({len(K)})'); axs[0].legend(loc='lower left', fontsize=8)
R_ = pd.read_csv(os.path.join(T, 'nonlandslide_replicates.csv')); Tm = R_[(R_.strategy == 'terrain_matched') & (R_.replicate == 1)]
axs[1].scatter(Tm.x_utm, Tm.y_utm, s=16, c=CAT[0], edgecolors='#fcfcfb', linewidths=.5, label=f'Non-landslide ({len(Tm)})'); axs[1].scatter(K.x_utm, K.y_utm, s=16, c=CAT[1], edgecolors='#fcfcfb', linewidths=.5, label=f'Landslide ({len(K)})'); axs[1].legend(loc='lower left', fontsize=8)
for f in range(1, 6):
    g = M[M.spatial_fold == f]; axs[2].scatter(g.x_utm, g.y_utm, s=16, c=CAT[f - 1], edgecolors='#fcfcfb', linewidths=.5, label=f'Fold {f} ({len(g)})')
axs[2].legend(loc='lower left', fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(MP, 'points_and_folds.png'), facecolor='#fcfcfb'); plt.close(fig)
print('maps written')
