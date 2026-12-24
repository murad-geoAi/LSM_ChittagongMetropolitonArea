"""13 (B) Coarse predictors: precipitation (~8 CHIRPS cells) and soil (~250 m).
Spatial CV for the 5 models with (i) precipitation removed, (ii) soil removed, (iii) both removed;
metric deltas vs the primary run (same code path, script 11), paired stratified bootstrap 95% CI
(2000 reps, seed 20261108) for every metric of every model (brief asks AUC and Brier for GPC and RF).
GPC full-data maps with and without each/both: agreement of probability and epistemic SD."""
import os, time, importlib
import numpy as np, pandas as pd
import lsm_core as lc
su = importlib.import_module('10_sens_util')
import plotstyle as ps
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

t0 = time.time()
raw = su.primary_raw(); df, lmap = su.prep(raw)
oof0 = pd.read_csv(os.path.join(su.SCACHE, 'oof_primary.csv'))
met0 = su.metrics_from_oof(oof0)
y = oof0.label.values
variants = {'no_precip': [f for f in su.F if f != 'precip_mm'],
            'no_soil': [f for f in su.F if f != 'soil_code'],
            'no_precip_no_soil': [f for f in su.F if f not in ('precip_mm', 'soil_code')]}
rows, drows = [], []
for v, feats in variants.items():
    oof, met, _ = su.cv_run(df, feats, tag=f'B_{v}')
    assert (oof.point_id.values == oof0.point_id.values).all()
    for m in su.MODELS5:
        rows.append(dict(variant=v, model=m, n_model_columns=len(lc.transformed_feature_names(feats, df)),
                         **met.loc[m, su.METRICS].to_dict()))
        bd = su.paired_boot_delta(y, oof0['p_' + m].values, oof['p_' + m].values, metrics=su.METRICS)
        for k in su.METRICS:
            drows.append(dict(variant=v, model=m, metric=k, primary=met0.loc[m, k], variant_value=met.loc[m, k],
                              delta=bd[k]['delta'], ci_lo=bd[k]['lo'], ci_hi=bd[k]['hi'],
                              ci_excludes_0=bool(bd[k]['lo'] > 0 or bd[k]['hi'] < 0)))
    print(v, met[['roc_auc', 'brier']].round(3).to_dict(), round(time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(su.TAB, 'S_B_coarse_predictors_metrics.csv'), index=False)
D = pd.DataFrame(drows); D.to_csv(os.path.join(su.TAB, 'S_B_coarse_predictors_deltas_bootCI.csv'), index=False)
print(D[(D.model.isin(['GPC', 'RF'])) & (D.metric.isin(['roc_auc', 'brier']))].round(4).to_string())

# ---------------------------------------------------------------- GPC maps
z0 = np.load(os.path.join(su.SCACHE, 'map_primary_GPC.npz'))
grid = su.load_grid(lmap)
maps = {}
for v, feats in variants.items():
    fn = os.path.join(su.SCACHE, f'map_B_{v}_GPC.npz')
    if not os.path.exists(fn):
        mp = lc.fit_final_and_map(df, feats, grid, models=('GPC',))['GPC']; a = mp['arrays']
        np.savez_compressed(fn, p_mean=a['p_mean'], epi_sd=a['epi_sd'], latent_sd=a['latent_sd'],
                            kernel=str(mp['model'].info['kernel']), lml=mp['model'].info['log_marginal_likelihood'])
    maps[v] = np.load(fn)
mrows = []
for v, z in maps.items():
    r = su.map_compare(z0['p_mean'], z['p_mean'], z0['epi_sd'], z['epi_sd'])
    mrows.append(dict(variant=v, kernel=str(z['kernel']), log_marginal_likelihood=float(z['lml']), **r))
MR = pd.DataFrame(mrows); MR.to_csv(os.path.join(su.TAB, 'S_B_GPC_map_agreement.csv'), index=False)
print(MR.T.to_string())

# ---------------------------------------------------------------- figure: difference maps (both removed - primary)
zb = maps['no_precip_no_soil']
dp = zb['p_mean'] - z0['p_mean']; de = zb['epi_sd'] - z0['epi_sd']
from common import AOI
outline = ps.aoi_outline(AOI)
fig, axs = plt.subplots(1, 2, figsize=(140 * ps.MM, 118 * ps.MM), constrained_layout=True)
for i, (ax, arr, lab) in enumerate(zip(axs, [dp, de], ['Δ probability p̄ (without − with)', 'Δ epistemic SD (without − with)'])):
    lim = float(np.quantile(np.abs(arr), 0.995))
    im = ax.imshow(ps.grid_to_array(grid.row, grid.col, arr), extent=ps.EXTENT, cmap='RdBu_r',
                   norm=TwoSlopeNorm(0, -lim, lim), interpolation='nearest')
    ps.draw_outline(ax, outline)
    ps.lonlat_ticks(ax, labels_left=(i == 0)); ps.panel_letter(ax, 'ab'[i])
    if i == 0:
        ps.north_arrow(ax, x=0.85, y=0.88); ps.scale_bar(ax, 2000)
    cax = ax.inset_axes([0.0, -0.08, 1.0, 0.025]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='both')
    cb.set_label(lab, fontsize=6.5); cb.ax.tick_params(labelsize=6)
r = MR.set_index('variant').loc['no_precip_no_soil']
fig.suptitle(f'GPC without precipitation and soil vs primary: Spearman ρ(p̄) = {r.spearman_p:.2f}, '
             f'MAD = {r.mad_p:.3f}, {r.pct_cells_change_fixed_class:.1f}% cells change class; '
             f'ρ(epi SD) = {r.spearman_episd:.2f}', fontsize=7)
ps.save(fig, 'FigS_B_GPC_difference_no_precip_soil')
su.save_part('13_B', dict(map_agreement=MR.to_dict('records'), runtime_s=time.time() - t0))
print('done', time.time() - t0)
