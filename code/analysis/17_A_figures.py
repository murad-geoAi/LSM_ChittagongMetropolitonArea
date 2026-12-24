"""17 Figures for A: (1) pooled spatial-OOF metrics across the 20 non-landslide draws by strategy and model;
(2) GPC per-cell mean and SD of p across the 10 random and the 10 terrain-matched draws."""
import os, importlib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import plotstyle as ps
from common import AOI
su = importlib.import_module('10_sens_util')

M = pd.read_csv(os.path.join(su.TAB, 'S_A_draws_metrics_long.csv'))
C = pd.read_csv(os.path.join(su.TAB, 'S_A_draws_checks_descriptives.csv'))
prim = pd.DataFrame(su.json.load(open(os.path.join(su.SPARTS, '11_baseline.json')))['metrics']).T
mets = [('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC'), ('brier', 'Brier score'), ('log_loss', 'Log loss'),
        ('ece', 'ECE (10 bins)'), ('mcc', 'MCC at 0.5')]
models = list(su.MODELS5)
fig, axs = plt.subplots(2, 3, figsize=(174 * ps.MM, 100 * ps.MM), constrained_layout=True)
rng = np.random.default_rng(1)
for ax, (k, lab), L in zip(axs.flat, mets, ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']):
    for i, m in enumerate(models):
        for j, (s, mk, off) in enumerate([('random', 'o', -0.17), ('terrain_matched', '^', 0.17)]):
            v = M[(M.model == m) & (M.strategy == s)][k].values
            x = i + off + rng.uniform(-0.05, 0.05, len(v))
            ax.scatter(x, v, s=7, marker=mk, facecolor=ps.MODEL_COLORS[m] if s == 'random' else 'white',
                       edgecolor=ps.MODEL_COLORS[m], lw=0.6, zorder=3)
            ax.hlines(v.mean(), i + off - 0.12, i + off + 0.12, color='black', lw=0.9, zorder=4)
        ax.scatter(i - 0.17, prim.loc[m, k], marker='x', s=14, color='black', lw=0.8, zorder=5)
    ax.set_xticks(range(len(models))); ax.set_xticklabels([ps.MODEL_LABELS[m] for m in models], rotation=30, ha='right')
    ax.set_ylabel(lab); ps.panel_letter(ax, L)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', color='grey', markersize=4, label='Random draws (n=10)'),
     Line2D([], [], marker='^', ls='', markerfacecolor='white', color='grey', markersize=4, label='Terrain-matched draws (n=10)'),
     Line2D([], [], marker='x', ls='', color='black', markersize=4, label='Primary set (random draw 1)'),
     Line2D([], [], color='black', lw=0.9, label='Mean over draws')]
fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.04))
ps.save(fig, 'FigS_A_metrics_by_nonlandslide_strategy')

# ---------------------------------------------------------------- maps
z = np.load(os.path.join(su.SCACHE, 'map_A_cell_mean_sd.npz'))
grid = pd.read_csv(su.GRID_CSV, usecols=['row', 'col'])
outline = ps.aoi_outline(AOI)
prim_raw = su.primary_raw(); Lp = prim_raw[prim_raw.label == 1]
fig, axs = plt.subplots(1, 4, figsize=(174 * ps.MM, 92 * ps.MM), constrained_layout=True)
sdmax = float(max(np.quantile(z['random_sd'], .995), np.quantile(z['terrain_matched_sd'], .995)))
panels = [('random_mean', 'Mean p̄, random draws', 'viridis', (0, 1)),
          ('random_sd', 'SD of p̄, random draws', 'magma_r', (0, sdmax)),
          ('terrain_matched_mean', 'Mean p̄, terrain-matched draws', 'viridis', (0, 1)),
          ('terrain_matched_sd', 'SD of p̄, terrain-matched draws', 'magma_r', (0, sdmax))]
for i, (ax, (key, lab, cm, (lo, hi))) in enumerate(zip(axs, panels)):
    im = ax.imshow(ps.grid_to_array(grid.row, grid.col, z[key]), extent=ps.EXTENT, cmap=cm, vmin=lo, vmax=hi,
                   interpolation='nearest')
    ps.draw_outline(ax, outline)
    ax.scatter(Lp.x_utm, Lp.y_utm, s=0.6, c='white', edgecolors='black', linewidths=0.15, zorder=6)
    ps.lonlat_ticks(ax, labels_left=(i == 0)); ps.panel_letter(ax, 'abcd'[i])
    if i == 0:
        ps.north_arrow(ax, x=0.82, y=0.88); ps.scale_bar(ax, 2000)
    cax = ax.inset_axes([0.0, -0.09, 1.0, 0.025]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label(lab, fontsize=6); cb.ax.tick_params(labelsize=5.5)
ps.save(fig, 'FigS_A_GPC_map_mean_sd_across_draws')
print('ok')
