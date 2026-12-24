from panels import *
p = pred(); L, N, E = points(); W = 9.15; pw = 8.25; ph = pw*RATIO; Hh = ph+0.85
b2 = [0.18134216862843452, 0.26868601697378913]; s = lc.classify(p.GPC_p_mean.values, [1/3, 2/3]); u = lc.classify(p.GPC_epi_sd.values, b2); C = s*3+u
t = pd.read_csv(os.path.join(REV, 'tables', 'T_bivariate_cells_all_schemes.csv')); t = t[t.scheme == 'C2_fixedP_uncJenks'].reset_index(drop=True)
assert np.allclose(np.bincount(C, minlength=9)/len(C)*100, t.area_pct, atol=0.02)
col = ['#4575B5', '#74ADD1', '#ABD9E9', '#DFF2F8', '#FFFFBF', '#FEE090', '#E60000', '#FF5500', '#FFA77F']
fig = plt.figure(figsize=(W*CM, Hh*CM)); ax = fig.add_axes([0.45/W, 0.42/Hh, pw/W, ph/Hh])
classed(ax, to_grid(p.row, p.col, C), np.arange(8)+0.5, col); panel(ax, None, "topo14", 6, rosesize=2300, roads=0.15, outl=0.7, cfs=3, tick=2.2)
ax.scatter(L.x_utm, L.y_utm, s=5, c='k', linewidths=0, zorder=7)
c = 0.092; cy = c/RATIO; x0, y0 = 0.135, 0.082; T = dict(transform=ax.transAxes, zorder=17)
for i, r in t.iterrows():
    a, b = divmod(i, 3); ax.add_patch(Rectangle((x0+b*c, y0+a*cy), c, cy, transform=ax.transAxes, fc=col[i], ec='none', zorder=16))
    ax.text(x0+(b+.5)*c, y0+(a+.5)*cy, f'{r.area_pct:.1f}\n{r.landslide_pct_cv:.1f}', fontsize=5.2, ha='center', va='center', color='w' if i in (0, 6) else 'k', linespacing=1.15, **T)
for j, v in enumerate(b2): ax.text(x0+(j+1)*c, y0-0.004, f'{v:.2f}', fontsize=5.2, ha='center', va='top', **T)
for j, v in enumerate((.33, .67)): ax.text(x0-0.006, y0+(j+1)*cy, f'{v:.2f}', fontsize=5.2, ha='right', va='center', **T)
ax.text(x0, y0-0.021, 'Uncertainty', fontsize=7.8, ha='left', va='top', **T); ax.text(x0-0.066, y0, 'Susceptibility', fontsize=7.8, rotation=90, ha='right', va='bottom', **T)
ar = dict(arrowstyle='-|>', lw=0.6, color='k', mutation_scale=5, shrinkA=0, shrinkB=0)
ax.annotate('', (x0+3*c, y0-0.034), (x0+2.25*c, y0-0.034), xycoords='axes fraction', arrowprops=ar, zorder=17); ax.annotate('', (x0-0.086, y0+3.02*cy), (x0-0.086, y0+2.55*cy), xycoords='axes fraction', arrowprops=ar, zorder=17)
ax.text(x0, y0+3*cy+0.008, 'Area (%), Landslides (%)', fontsize=5.8, ha='left', va='bottom', **T)
ax.scatter([x0+0.012], [y0+3*cy+0.036], s=5, c='k', linewidths=0, transform=ax.transAxes, zorder=17); ax.text(x0+0.032, y0+3*cy+0.036, 'Landslide', fontsize=5.8, va='center', **T)
save(fig, 'Figure_12')
