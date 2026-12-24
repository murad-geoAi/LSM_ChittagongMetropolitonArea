from panels import *
p = grid(); z = np.load(os.path.join(H, 'data', 'gpc_draws_mean_sd.npz')); L, N, E = points(); W = 16.5; pw, gx = 3.50, 0.61; ph = pw*RATIO; Hh = ph+0.62
fig = plt.figure(figsize=(W*CM, Hh*CM)); x = (W-4*pw-3*gx)/2; bs = [.03, .06, .09, .12]; cs = ['#FFFFD4', '#FED98E', '#FE9929', '#CC4C02', '#7A2A04']
for i, k in enumerate(['random_mean', 'random_sd', 'terrain_matched_mean', 'terrain_matched_sd']):
    ax = fig.add_axes([x/W, 0.31/Hh, pw/W, ph/Hh]); v = z[k]; mean = k.endswith('mean')
    classed(ax, to_grid(p.row, p.col, v), [.2, .4, .6, .8] if mean else bs, SUSC if mean else cs); panel(ax, 'abcd'[i]+')')
    ax.scatter(L.x_utm, L.y_utm, s=0.9, c='k', linewidths=0, zorder=7)
    it = list(zip(SUSC, SNAME)) if mean else list(zip(cs, ['< 0.03', '0.03 - 0.06', '0.06 - 0.09', '0.09 - 0.12', f'0.12 - {v.max():.2f}']))
    legend(ax, 'Mean' if mean else 'SD', it, 0.035, 0.045, 4.7, 5.2, 0.043, 0.052, 0.027, 0.014, edge='#555555'); print(k, v.min(), v.max(), np.bincount(np.searchsorted([.2, .4, .6, .8] if mean else bs, v))/len(v)*100); x += pw+gx
save(fig, 'Figure_14')
