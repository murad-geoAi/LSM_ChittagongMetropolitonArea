"""05 Deploy the Bayesian models (refit on all 270 rows), predict all 94,022 cells, latent posterior +
probability-scale uncertainty decomposition, verification against sklearn, informativeness checks, maps."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from scipy.special import expit
import lsm_core as lc
from common import *
import plotstyle as ps
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import joblib

R = {}
F = features()
df, lmap = load_primary('qc119')
grid = load_grid(lmap)
assert len(grid) == 94022
sel = json.load(open(os.path.join(PARTS, '04_metrics.json')))['selection']['selected']
other = 'BLR' if sel == 'GPC' else 'GPC'
R['selected_model'] = sel

dep = lc.fit_final_and_map(df, F, grid, models=('GPC', 'BLR'))
joblib.dump({m: dep[m]['model'] for m in dep}, os.path.join(CACHE, 'final_models_qc119.joblib'))

# ---------------- verification
gpc_fm = dep['GPC']['model']; clf = gpc_fm.est.named_steps['clf']
Z = gpc_fm.est.named_steps['prep'].transform(grid[F])
mu_s, var_s = clf.latent_mean_and_variance(Z)
a = dep['GPC']['arrays']
p_sk = clf.predict_proba(Z)[:, 1]
ver = dict(gpc_latent_mean_maxabs_vs_sklearn=float(np.abs(a['latent_mean'] - mu_s).max()),
           gpc_latent_var_maxabs_vs_sklearn=float(np.abs(a['latent_sd'] ** 2 - var_s).max()),
           gpc_erf_replication_maxabs_vs_predict_proba=float(np.abs(lc.sklearn_erf_predictive(a['latent_mean'], a['latent_sd'] ** 2) - p_sk).max()),
           gpc_GH64_vs_predict_proba_maxabs=float(np.abs(a['p_mean'] - p_sk).max()),
           gpc_GH64_vs_predict_proba_meanabs=float(np.abs(a['p_mean'] - p_sk).mean()))
rng = np.random.default_rng(lc.MASTER_SEED)
for m in ('GPC', 'BLR'):
    A = dep[m]['arrays']
    ver[f'{m}_total_minus_(epi+alea)_maxabs'] = float(np.abs(A['total'] - (A['epi_var'] + A['alea'])).max())
    s = rng.choice(len(grid), 1000, replace=False)
    f = A['latent_mean'][s, None] + A['latent_sd'][s, None] * rng.standard_normal((1000, 10000))
    pp = expit(f)
    ver[f'{m}_MC10000_vs_GH_mean_maxabs_1000cells'] = float(np.abs(pp.mean(1) - A['p_mean'][s]).max())
    ver[f'{m}_MC10000_vs_GH_epiSD_maxabs_1000cells'] = float(np.abs(pp.std(1) - A['epi_sd'][s]).max())
    ver[f'{m}_prob_range'] = [float(A['p_mean'].min()), float(A['p_mean'].max())]
    ver[f'{m}_n_cells'] = int(np.isfinite(A['p_mean']).sum())
blr = dep['BLR']['model'].est.named_steps['clf']
ver['BLR_GH_vs_predict_maxabs'] = float(np.abs(dep['BLR']['p_model'] - dep['BLR']['arrays']['p_mean']).max())
R['verification'] = ver
print(json.dumps(ver, indent=1))

# ---------------- hyperparameters / coefficients
R['final_GPC'] = dict(kernel=str(clf.kernel_), log_marginal_likelihood=float(clf.log_marginal_likelihood_value_),
                      constant=float(clf.kernel_.k1.constant_value), length_scale=float(clf.kernel_.k2.length_scale),
                      n_restarts=lc.GPC_RESTARTS, bounds='constant [1e-2,1e3], length scale [1e-2,1e3]')
cols = ['intercept'] + lc.transformed_feature_names(F, df)
sd = np.sqrt(np.diag(blr.cov_))
coef = pd.DataFrame(dict(column=cols, post_mean=blr.coef_map_, post_sd=sd, cri_lo=blr.coef_map_ - 1.96 * sd,
                         cri_hi=blr.coef_map_ + 1.96 * sd))
coef.to_csv(os.path.join(TAB, 'T_BLR_posterior_coefficients.csv'), index=False)
R['final_BLR'] = dict(alpha=blr.alpha_, prior_sd=float(1 / np.sqrt(blr.alpha_)), log_evidence=float(blr.log_evidence_),
                      alpha_at_grid_bound=blr.alpha_at_bound_, coefficients=coef.to_dict('records'))
fi = pd.read_csv(os.path.join(TAB, 'T_spatial_cv_fold_hyperparameters.csv'))
R['fold_hyperparameters'] = fi.to_dict('records')

# ---------------- per-cell output
cell = grid[['row', 'col', 'x_utm', 'y_utm', 'lulc_code']].copy()
cell['water_cell'] = (grid.lulc_code.round() == 1).astype(int)
for m in ('GPC', 'BLR'):
    A = dep[m]['arrays']
    for k in ['latent_mean', 'latent_sd', 'p_mean', 'epi_sd', 'alea', 'total', 'MI', 'H_total', 'H_exp']:
        cell[f'{m}_{k}'] = A[k]
cell['GPC_p_sklearn'] = p_sk
cell.to_parquet(os.path.join(CACHE, 'grid_predictions.parquet'), index=False)
cell.to_csv(os.path.join(TAB, 'grid_predictions_94022cells.csv'), index=False, float_format='%.6g')
assert cell.notna().all().all() and len(cell) == 94022

summ = {}
for m in ('GPC', 'BLR'):
    summ[m] = {k: dict(min=float(cell[f'{m}_{k}'].min()), p05=float(cell[f'{m}_{k}'].quantile(.05)),
                       median=float(cell[f'{m}_{k}'].median()), mean=float(cell[f'{m}_{k}'].mean()),
                       p95=float(cell[f'{m}_{k}'].quantile(.95)), max=float(cell[f'{m}_{k}'].max()))
               for k in ['latent_mean', 'latent_sd', 'p_mean', 'epi_sd', 'alea', 'total', 'MI']}
    summ[m]['share_epi_of_total_var_median'] = float(np.median(cell[f'{m}_epi_sd'] ** 2 / cell[f'{m}_total']))
    summ[m]['spearman_epiSD_vs_p'] = float(stats.spearmanr(cell[f'{m}_epi_sd'], cell[f'{m}_p_mean'])[0])
    summ[m]['spearman_epiSD_vs_p(1-p)'] = float(stats.spearmanr(cell[f'{m}_epi_sd'], cell[f'{m}_total'])[0])
    summ[m]['spearman_epiSD_vs_latentSD'] = float(stats.spearmanr(cell[f'{m}_epi_sd'], cell[f'{m}_latent_sd'])[0])
    summ[m]['spearman_MI_vs_epiSD'] = float(stats.spearmanr(cell[f'{m}_epi_sd'], cell[f'{m}_MI'])[0])
summ['spearman_GPC_vs_BLR_p'] = float(stats.spearmanr(cell.GPC_p_mean, cell.BLR_p_mean)[0])
summ['spearman_GPC_vs_BLR_epiSD'] = float(stats.spearmanr(cell.GPC_epi_sd, cell.BLR_epi_sd)[0])
summ['mean_abs_diff_GPC_BLR_p'] = float(np.abs(cell.GPC_p_mean - cell.BLR_p_mean).mean())
R['grid_summary'] = summ

# resubstitution predictions at training points + excluded 32
tr = df[['point_id', 'label', 'spatial_fold', 'block_id', 'x_utm', 'y_utm']].copy()
for m in ('GPC', 'BLR'):
    mu, var = dep[m]['model'].latent(df); A = lc.decompose_uncertainty(mu, var)
    tr[f'{m}_p'] = A['p_mean']; tr[f'{m}_epi_sd'] = A['epi_sd']; tr[f'{m}_latent_sd'] = A['latent_sd']
tr.to_csv(os.path.join(CACHE, 'training_points_resub.csv'), index=False)
R['resubstitution_metrics'] = {m: lc.binary_metrics(tr.label.values, tr[f'{m}_p'].values) for m in ('GPC', 'BLR')}
a151, _ = load_primary('all151')
ex = a151[(a151.label == 1) & (a151.qc_class != 'documented')]
R['excluded32_full_model'] = {m: dict(mean_p=float(dep[m]['model'].predict(ex).mean()),
                                      share_ge_0_5=float((dep[m]['model'].predict(ex) >= .5).mean())) for m in ('GPC', 'BLR')}

# ---------------- informativeness (i) OOF epistemic SD terciles
oof = pd.read_csv(os.path.join(CACHE, 'oof_spatial_qc119.csv'))
y = oof.label.values
inf_rows = []; Ri = {}
for m in ('GPC', 'BLR'):
    A = lc.decompose_uncertainty(oof['mu_' + m].values, oof['var_' + m].values)
    oof[f'epi_sd_{m}'] = A['epi_sd']; oof[f'latent_sd_{m}'] = A['latent_sd']
    p = A['p_mean']; se = (p - y) ** 2; err = ((p >= .5) != y).astype(float)
    Ri[m] = {}
    for unc in ('epi_sd', 'latent_sd'):
        u = A[unc]; t = pd.qcut(u, 3, labels=['low', 'mid', 'high'])
        for lev in ['low', 'mid', 'high']:
            mk = (t == lev)
            bse = [np.mean(se[mk][rng.integers(0, mk.sum(), mk.sum())]) for _ in range(2000)]
            ber = [np.mean(err[mk][rng.integers(0, mk.sum(), mk.sum())]) for _ in range(2000)]
            inf_rows.append(dict(model=m, uncertainty=unc, tercile=lev, n=int(mk.sum()), u_min=float(u[mk].min()), u_max=float(u[mk].max()),
                                 brier=float(se[mk].mean()), brier_lo=lc.ci(bse)[0], brier_hi=lc.ci(bse)[1],
                                 error_rate=float(err[mk].mean()), err_lo=lc.ci(ber)[0], err_hi=lc.ci(ber)[1],
                                 mean_p=float(p[mk].mean()), landslide_share=float(y[mk].mean())))
        # partial association: residualise squared error and u on p(1-p) (rank-based)
        b = p * (1 - p)
        rs = lambda v: stats.rankdata(v) - np.polyval(np.polyfit(stats.rankdata(b), stats.rankdata(v), 1), stats.rankdata(b))
        Ri[m][unc] = dict(spearman_u_sqerr=float(stats.spearmanr(u, se)[0]), p_spearman=float(stats.spearmanr(u, se)[1]),
                          spearman_u_p1mp=float(stats.spearmanr(u, b)[0]),
                          partial_spearman_u_sqerr_given_p1mp=float(np.corrcoef(rs(u), rs(se))[0, 1]))
INF = pd.DataFrame(inf_rows); INF.to_csv(os.path.join(TAB, 'T_uncertainty_informativeness_OOF_terciles.csv'), index=False)
oof.to_csv(os.path.join(CACHE, 'oof_spatial_qc119_with_unc.csv'), index=False)
R['informativeness_oof'] = dict(terciles=INF.to_dict('records'), correlations=Ri)

# ---------------- informativeness (ii) distance to training data (grid)
gd = {}
xy_tr = df[['x_utm', 'y_utm']].values; xy_g = grid[['x_utm', 'y_utm']].values
geo = cKDTree(xy_tr).query(xy_g)[0]
cell['dist_geo_train_m'] = geo
for m in ('GPC', 'BLR'):
    pre = dep[m]['model'].est.named_steps['prep']
    fz = cKDTree(pre.transform(df[F])).query(pre.transform(grid[F]))[0]
    cell[f'dist_feat_train_{m}'] = fz
    gd[m] = {}
    for unc in ('epi_sd', 'latent_sd'):
        u = cell[f'{m}_{unc}']
        gd[m][unc] = dict(spearman_vs_feature_dist=float(stats.spearmanr(u, fz)[0]),
                          spearman_vs_geo_dist=float(stats.spearmanr(u, geo)[0]))
R['informativeness_grid'] = gd
R['informativeness_grid_note'] = ('feature distance = Euclidean distance to nearest training point in the model input space '
                                  '(standardised continuous + 0/1 one-hot, scaler of the deployed model); geographic = nearest training point (m).')
cell[['row', 'col', 'dist_geo_train_m', 'dist_feat_train_GPC', 'dist_feat_train_BLR']].to_parquet(os.path.join(CACHE, 'grid_distances.parquet'))
print(json.dumps(gd, indent=1)); print(INF.round(3).to_string())
save_part('05_deploy', R)

# ================= figures
outline = ps.aoi_outline(AOI)
TH = [0.2, 0.4, 0.6, 0.8]

def basemap(ax, left=True, bottom=True, arrow=True, bar=True):
    ps.lonlat_ticks(ax, labels_left=left, labels_bottom=bottom)
    ps.draw_outline(ax, outline, lw=0.4)
    if arrow: ps.north_arrow(ax, x=0.85, y=0.88)
    if bar: ps.scale_bar(ax, 2000)

def susc_unc_figure(m, name, extra_latent=False):
    A = {k: ps.grid_to_array(cell.row, cell.col, cell[f'{m}_{k}']) for k in ['p_mean', 'epi_sd', 'latent_sd']}
    n = 3 if extra_latent else 2
    fig, axs = plt.subplots(1, n, figsize=((58 * n) * ps.MM, 105 * ps.MM))
    cm5 = mcolors.ListedColormap(ps.TIER_COLORS); nm5 = mcolors.BoundaryNorm([0] + TH + [1], 5)
    im0 = axs[0].imshow(A['p_mean'], extent=ps.EXTENT, cmap=cm5, norm=nm5, interpolation='nearest')
    lsx = df[df.label == 1]
    axs[0].scatter(lsx.x_utm, lsx.y_utm, s=2.5, c='#D55E00', edgecolors='black', linewidths=0.2, zorder=6, label='Landslide (n = 119)')
    axs[0].legend(loc='lower right', fontsize=5.5, handletextpad=0.2, borderpad=0.3, markerscale=1.5, frameon=True, framealpha=0.9, edgecolor='none')
    basemap(axs[0])
    cax = axs[0].inset_axes([0.0, -0.11, 1.0, 0.03])
    cb = fig.colorbar(im0, cax=cax, orientation='horizontal', ticks=[0.1, 0.3, 0.5, 0.7, 0.9])
    cb.ax.set_xticklabels(['Very\nlow', 'Low', 'Mod.', 'High', 'Very\nhigh'], fontsize=6)
    cb.set_label(f'{m} π̄ class (breaks 0.2, 0.4, 0.6, 0.8)', fontsize=6.5)
    im1 = axs[1].imshow(A['epi_sd'], extent=ps.EXTENT, cmap='magma_r', interpolation='nearest')
    basemap(axs[1], left=False, arrow=False, bar=False)
    cax = axs[1].inset_axes([0.0, -0.11, 1.0, 0.03])
    cb = fig.colorbar(im1, cax=cax, orientation='horizontal'); cb.set_label('Epistemic SD of p (probability scale)', fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    if extra_latent:
        im2 = axs[2].imshow(A['latent_sd'], extent=ps.EXTENT, cmap='cividis', interpolation='nearest')
        basemap(axs[2], left=False, arrow=False, bar=False)
        cax = axs[2].inset_axes([0.0, -0.11, 1.0, 0.03])
        cb = fig.colorbar(im2, cax=cax, orientation='horizontal'); cb.set_label('Latent SD of f (logit scale)', fontsize=6.5)
        cb.ax.tick_params(labelsize=6)
    for i, ax in enumerate(axs): ps.panel_letter(ax, f'({"abc"[i]})', x=0.0, y=1.01)
    fig.subplots_adjust(wspace=0.08, bottom=0.14)
    ps.save(fig, name)

susc_unc_figure(sel, 'Fig_susceptibility_uncertainty_map')
susc_unc_figure(sel, f'FigS_susceptibility_epiSD_latentSD_{sel}', extra_latent=True)
susc_unc_figure(other, f'FigS_susceptibility_epiSD_latentSD_{other}', extra_latent=True)

# continuous maps both models: p, MI, aleatory
fig, axs = plt.subplots(1, 4, figsize=(174 * ps.MM, 92 * ps.MM))
for j, (m, k, cmap, lab) in enumerate([(sel, 'p_mean', 'viridis', f'{sel} π̄'), (other, 'p_mean', 'viridis', f'{other} π̄'),
                                       (sel, 'MI', 'magma_r', f'{sel} mutual information (nats)'),
                                       (sel, 'alea', 'cividis', f'{sel} aleatory E[p(1−p)]')]):
    ax = axs[j]
    im = ax.imshow(ps.grid_to_array(cell.row, cell.col, cell[f'{m}_{k}']), extent=ps.EXTENT, cmap=cmap,
                   vmin=0 if k == 'p_mean' else None, vmax=1 if k == 'p_mean' else None, interpolation='nearest')
    basemap(ax, left=(j == 0), arrow=(j == 0), bar=(j == 0))
    cax = ax.inset_axes([0.0, -0.09, 1.0, 0.03]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    if k == 'p_mean': cb.set_ticks([0.2, 0.4, 0.6, 0.8])
    cb.set_label(lab, fontsize=6); cb.ax.tick_params(labelsize=5.5)
    ps.panel_letter(ax, f'({"abcd"[j]})', x=0.0)
fig.subplots_adjust(wspace=0.06, bottom=0.14); ps.save(fig, 'FigS_probability_MI_aleatory_maps')

# epistemic SD vs pi hexbin (both models) with theoretical envelope
fig, axs = plt.subplots(1, 2, figsize=(174 * ps.MM, 70 * ps.MM), sharey=False)
for ax, m, l in zip(axs, ('GPC', 'BLR'), ['(a)', '(b)']):
    hb = ax.hexbin(cell[f'{m}_p_mean'], cell[f'{m}_epi_sd'], gridsize=70, bins='log', cmap='viridis', mincnt=1, lw=0)
    pp = np.linspace(0.001, 0.999, 300)
    ax.plot(pp, np.sqrt(pp * (1 - pp)), color='#D55E00', lw=0.8, ls='--', label='√[π̄(1−π̄)] (total SD bound)')
    ax.set_xlabel('Predictive mean π̄'); ax.set_ylabel('Epistemic SD of p')
    ax.set_ylim(0, cell[f'{m}_epi_sd'].max() * 1.15); ax.set_xlim(0, 1)
    ax.text(0.02, 0.97, f"{m}; Spearman(SD, π̄(1−π̄)) = {summ[m]['spearman_epiSD_vs_p(1-p)']:.2f}", transform=ax.transAxes, va='top', fontsize=6.5)
    cb = fig.colorbar(hb, ax=ax, pad=0.01); cb.set_label('Cells (log)', fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ps.panel_letter(ax, l)
axs[0].legend(loc='lower center', fontsize=6)
fig.tight_layout(); ps.save(fig, 'Fig_epiSD_vs_probability')

# informativeness figure
fig, axs = plt.subplots(1, 3, figsize=(174 * ps.MM, 58 * ps.MM))
for j, m in enumerate(('GPC', 'BLR')):
    s = INF[(INF.model == m) & (INF.uncertainty == 'epi_sd')]
    x = np.arange(3) + (j - 0.5) * 0.3
    axs[0].errorbar(x, s.brier, yerr=[s.brier - s.brier_lo, s.brier_hi - s.brier], fmt='o', color=ps.MODEL_COLORS[m], ms=3, capsize=1.5, lw=0.7, label=m)
axs[0].set_xticks(range(3)); axs[0].set_xticklabels(['Low', 'Middle', 'High']); axs[0].set_xlabel('Epistemic-SD tercile (spatial OOF)')
axs[0].set_ylabel('Brier score'); axs[0].legend(fontsize=6)
for ax, dcol, xl in [(axs[1], 'dist_feat_train_{m}', 'Feature-space distance to nearest training point'),
                     (axs[2], 'dist_geo_train_m', 'Distance to nearest training point (km)')]:
    for m in ('GPC', 'BLR'):
        d = cell[dcol.format(m=m)].values; u = cell[f'{m}_epi_sd'].values
        if 'geo' in dcol: d = d / 1000
        bins = np.quantile(d, np.linspace(0, 1, 21))
        bi = np.clip(np.digitize(d, bins[1:-1]), 0, 19)
        xm = [np.median(d[bi == b]) for b in range(20)]; ym = [np.median(u[bi == b]) for b in range(20)]
        q1 = [np.quantile(u[bi == b], .25) for b in range(20)]; q3 = [np.quantile(u[bi == b], .75) for b in range(20)]
        ax.fill_between(xm, q1, q3, color=ps.MODEL_COLORS[m], alpha=0.2, lw=0)
        ax.plot(xm, ym, 'o-', ms=2, color=ps.MODEL_COLORS[m], lw=0.8,
                label=f"{m} ρ = {gd[m]['epi_sd']['spearman_vs_feature_dist' if 'feat' in dcol else 'spearman_vs_geo_dist']:.2f}")
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel('Epistemic SD (median, IQR)'); ax.legend(fontsize=6)
for ax, l in zip(axs, ['(a)', '(b)', '(c)']): ps.panel_letter(ax, l)
fig.tight_layout(); ps.save(fig, 'Fig_uncertainty_informativeness')
print('done 05')


