from panels import *; import json
from matplotlib.lines import Line2D
g = grid(); L, N, E = points(); W = 8.6; pw = 7.7; ph = pw*RATIO; Hh = ph+0.8
b2f = {int(a): b for a, b in json.load(open(os.path.join(DS, 'tables', '_sampling_params.json')))['block_to_fold'].items()}
bl = np.floor((g.x_utm-XMIN)/2000).astype(int)*1000+np.floor((YMAX-g.y_utm)/2000).astype(int); f = bl.map(b2f); assert f.notna().all()
fig = plt.figure(figsize=(W*CM, Hh*CM)); ax = fig.add_axes([0.45/W, 0.4/Hh, pw/W, ph/Hh])
col = ['#FFD37F', '#BEE8FF', '#A3D977', '#FFFF73', '#F0B6D8']
classed(ax, to_grid(g.row, g.col, f.values), np.arange(4)+1.5, col); panel(ax, None, 'topo14', 6, rosesize=2300, roads=0.12, outl=0.7, cfs=2.7, tick=2)
bx, by = sorted(set(bl//1000)), sorted(set(bl % 1000))
for b in sorted(set(bl)): ax.add_patch(Rectangle((XMIN+(b//1000)*2000, YMAX-(b % 1000+1)*2000), 2000, 2000, fc='none', ec='#4E4E4E', lw=0.4, zorder=4))
kN = dict(marker='s', s=4.5, c='w', edgecolors='k', linewidths=0.4); kL = dict(marker='o', s=7, c='k', linewidths=0)
ax.scatter(N.x_utm, N.y_utm, zorder=6, **kN); ax.scatter(L.x_utm, L.y_utm, zorder=7, **kL)
t = pd.read_csv(os.path.join(REV, 'tables', 'T_fold_composition.csv'))
T = dict(transform=ax.transAxes, zorder=16, va='center', fontsize=5.8)
legend(ax, 'Spatial Folds', [(c, f'Fold {r.fold} ({r.test_landslides} L / {r.test_nonlandslides} NL)') for c, r in zip(col, t.itertuples())], 0.035, 0.125, 5.8, 6.6, 0.028, 0.045, 0.018, 0.015, edge='#555555')
for y, kk, s in ((0.098, kL, 'Landslide (L)'), (0.071, kN, 'Non-landslide (NL)')): ax.scatter([0.0575], [y], transform=ax.transAxes, zorder=16, **kk); ax.text(0.095, y, s, **T)
ax.add_patch(Rectangle((0.035, 0.035), 0.045, 0.018, transform=ax.transAxes, fc='none', ec='#4E4E4E', lw=0.5, zorder=16)); ax.text(0.095, 0.044, '2 km Block', **T)
print(len(set(bl)), 'blocks', t.to_string()); save(fig, 'Figure_05')
