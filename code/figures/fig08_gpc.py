from panels import *
p = pred(); L, N, E = points(); W = 16.5; pw = 7.35; ph = pw*RATIO; Hh = ph+0.8
fig = plt.figure(figsize=(W*CM, Hh*CM)); P = p.GPC_p_mean.values; U = p.GPC_epi_sd.values; br = [.2, .4, .6, .8]
for i, x in enumerate((0.42, W-0.42-pw)):
    ax = fig.add_axes([x/W, 0.4/Hh, pw/W, ph/Hh])
    if i == 0:
        classed(ax, to_grid(p.row, p.col, P), br, SUSC); items = [(c, f'{n} ({r})') for c, n, r in zip(SUSC, SNAME, ['< 0.2', '0.2 - 0.4', '0.4 - 0.6', '0.6 - 0.8', '> 0.8'])]
        print(np.bincount(np.searchsorted(br, P))/len(P)*100)
    else:
        bu = [.1, .2, .3, .35]; cu = ['#FFFFD4', '#FED98E', '#FE9929', '#CC4C02', '#7A2A04']; classed(ax, to_grid(p.row, p.col, U), bu, cu)
        items = list(zip(cu, [f'{U.min():.2f} - 0.10', '0.10 - 0.20', '0.20 - 0.30', '0.30 - 0.35', f'0.35 - {U.max():.2f}'])); print(np.bincount(np.searchsorted(bu, U))/len(U)*100)
    panel(ax, 'ab'[i]+')', 'topo14', 6, 24, rosesize=2300, roads=0.12, outl=0.6, cfs=2.7, tick=2)
    if i == 0:
        ax.scatter(L.x_utm, L.y_utm, s=6, c='k', linewidths=0, zorder=7); ax.scatter([0.0575], [0.045], s=6, c='k', transform=ax.transAxes, zorder=16, linewidths=0); ax.text(0.095, 0.045, 'Landslide', transform=ax.transAxes, fontsize=5.8, va='center', zorder=16)
    legend(ax, ['Susceptibility', 'Epistemic SD'][i], items, 0.035, 0.07 if i == 0 else 0.04, 5.8, 6.8, 0.030, 0.045, 0.020, 0.015, edge='#555555')
save(fig, 'Figure_08')
