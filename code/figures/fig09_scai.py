"""Same chart as analysis script 06 (Fig_SCAI), redrawn from T_SCAI_all_schemes.csv with the class colours of the new map."""
from arcstyle import *; from matplotlib.patches import Patch
SUSC = ['#38A0D0', '#A9CFAC', '#F2FA7E', '#FBA24A', '#F02B1D']
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False})
SC = pd.read_csv(os.path.join(REV, 'tables', 'T_SCAI_all_schemes.csv')); SC['scai'] = pd.to_numeric(SC.scai, errors='coerce').fillna(np.inf)
fig, axs = plt.subplots(1, 3, figsize=(16.5*CM, 6.6*CM), sharey=True); f = lambda v: '∞' if not np.isfinite(v) else (f'{v:.2f}' if v < 10 else f'{v:.1f}')
for ax, sc, l, n in zip(axs, ['fixed', 'jenks', 'quantile'], 'abc', ['Fixed thresholds', 'Natural breaks', 'Equal-area classes']):
    q = SC[(SC.model == 'GPC') & (SC.scheme == sc)]; t, r = q[q.assignment == 'cv'], q[q.assignment == 'resub']; x = np.arange(5); assert len(t) == len(r) == 5
    ax.bar(x-0.2, t.area_pct, 0.38, color='#BFBFBF', edgecolor='k', lw=0.4); ax.bar(x+0.2, t.landslide_pct, 0.38, color=SUSC, edgecolor='k', lw=0.4)
    ax.plot(x+0.2, r.landslide_pct, 'D', ms=2.6, mfc='none', mec='k', mew=0.6)
    for i, (a, b) in enumerate(zip(t.scai, r.scai)): ax.text(i, max(t.area_pct.iloc[i], t.landslide_pct.iloc[i], r.landslide_pct.iloc[i])+2, f'{f(a)}\n({f(b)})', ha='center', va='bottom', fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(['Very\nLow', 'Low', 'Mod.', 'High', 'Very\nHigh']); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.spines["left"].set_bounds(0, 100); ax.text(0.0, 1.02, f'{l}) {n}', transform=ax.transAxes, fontsize=8)
axs[0].set_ylabel('Percentage (%)')
fig.legend(handles=[Patch(fc='#BFBFBF', ec='k', lw=0.4, label='Area'), Patch(fc=SUSC[3], ec='k', lw=0.4, label='Landslides, unseen folds'), plt.Line2D([], [], marker='D', ls='', mfc='none', mec='k', ms=3, label='Landslides, refitted model')], loc='lower center', ncol=3, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'Figure_09', 600)
