"""04 Evaluation of the spatial OOF predictions: metrics + bootstrap CIs (stratified and block),
thresholds (0.5, training-Youden, 80 % specificity), paired tests, calibration analysis,
Friedman/Nemenyi, random-vs-spatial contrast, model-selection rule, failure-type breakdown,
all-151 sensitivity and the 32 QC-excluded landslides. Figures: ROC/PR, reliability, FNR/FPR, random vs spatial."""
import os, itertools, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_curve, precision_recall_curve
import lsm_core as lc
from common import *
import plotstyle as ps
import matplotlib.pyplot as plt

NB = 2000
SEED = lc.MASTER_SEED
MAIN = lc.MODEL_ORDER                    # 6 models (RF-cal-iso supplementary)
ALL = MAIN + ['GPC-ARD']
oof = pd.read_csv(os.path.join(CACHE, 'oof_spatial_qc119.csv'))
y = oof.label.values.astype(int)
R = {}

def fmt(v, lo, hi, d=3):
    return f'{v:.{d}f} ({lo:.{d}f}–{hi:.{d}f})'

# ------------------------------------------------------------------ A. pooled metrics + bootstrap
idx_s = lc.bootstrap_indices(y, NB, SEED)
idx_b = lc.bootstrap_indices(y, NB, SEED + 1, groups=oof.block_id.values)

def boot(m, idx):
    return m, lc.bootstrap_metric_samples(y, oof['p_' + m].values, idx)

BS = dict(Parallel(n_jobs=8)(delayed(boot)(m, idx_s) for m in ALL))
BB = dict(Parallel(n_jobs=8)(delayed(boot)(m, idx_b) for m in ALL))
rows, rows_b, Rm = [], [], {}
for m in ALL:
    pt = lc.binary_metrics(y, oof['p_' + m].values)
    r = dict(model=m); rb = dict(model=m); Rm[m] = {}
    for k in lc.HEADLINE:
        lo, hi = lc.ci(BS[m][k]); blo, bhi = lc.ci(BB[m][k])
        r[k] = pt[k]; r[k + '_lo'] = lo; r[k + '_hi'] = hi
        rb[k] = pt[k]; rb[k + '_lo'] = blo; rb[k + '_hi'] = bhi
        Rm[m][k] = dict(est=pt[k], ci95_strat=[lo, hi], ci95_block=[blo, bhi])
    for k in ['tp', 'fp', 'tn', 'fn']:
        r[k] = pt[k]; Rm[m][k] = pt[k]
    rows.append(r); rows_b.append(rb)
T = pd.DataFrame(rows); T.to_csv(os.path.join(TAB, 'T_spatial_oof_metrics_CI_stratboot.csv'), index=False)
pd.DataFrame(rows_b).to_csv(os.path.join(TAB, 'T_spatial_oof_metrics_CI_blockboot.csv'), index=False)
pretty = pd.DataFrame({k: [fmt(r[k], r[k + '_lo'], r[k + '_hi']) for r in rows] for k in lc.HEADLINE},
                      index=[r['model'] for r in rows])
pretty.to_csv(os.path.join(TAB, 'T_headline_spatial_oof_pretty.csv'))
print(pretty[['roc_auc', 'brier', 'log_loss', 'ece', 'mcc', 'fnr']].to_string())
R['spatial_oof_pooled'] = Rm
R['bootstrap'] = dict(n=NB, stratified='resample landslides and non-landslides separately with replacement',
                      block='resample 2 km blocks (block_id) with replacement; replicates with one class only redrawn',
                      n_blocks=int(oof.block_id.nunique()), seed_strat=SEED, seed_block=SEED + 1)

# per-fold mean +- SD
fm = pd.read_csv(os.path.join(TAB, 'T_spatial_cv_fold_metrics.csv'))
fsum = fm.groupby('model')[lc.HEADLINE].agg(['mean', 'std'])
fsum.to_csv(os.path.join(TAB, 'T_spatial_cv_fold_mean_sd.csv'))
R['spatial_fold_mean_sd'] = {m: {k: dict(mean=float(fsum.loc[m, (k, 'mean')]), sd=float(fsum.loc[m, (k, 'std')]))
                                 for k in lc.HEADLINE} for m in fsum.index}

# ------------------------------------------------------------------ B. thresholds
thr_rows = []; Rt = {}
for m in ALL:
    p = oof['p_' + m].values
    tY = oof['youden_thr_' + m].values
    yhat = p >= tY
    fn = np.sum(~yhat & (y == 1)); tp = np.sum(yhat & (y == 1)); fp = np.sum(yhat & (y == 0)); tn = np.sum(~yhat & (y == 0))
    fnrY = fn / (fn + tp); fprY = fp / (fp + tn)
    bfn = []; bfp = []; b80 = []
    for idx in idx_s:
        yy = y[idx]; hh = yhat[idx]
        bfn.append(np.mean(~hh[yy == 1])); bfp.append(np.mean(hh[yy == 0]))
        b80.append(lc.fnr_at_specificity(yy, p[idx], 0.8)[0])
    f80, t80, _ = lc.fnr_at_specificity(y, p, 0.8)
    thr_rows.append(dict(model=m, youden_thr_by_fold=';'.join(f'{t:.3f}' for t in pd.unique(tY)),
                         fnr_youden=fnrY, fnr_youden_lo=lc.ci(bfn)[0], fnr_youden_hi=lc.ci(bfn)[1],
                         fpr_youden=fprY, fpr_youden_lo=lc.ci(bfp)[0], fpr_youden_hi=lc.ci(bfp)[1],
                         thr_spec80=t80, fnr_at_spec80=f80, fnr_at_spec80_lo=lc.ci(b80)[0], fnr_at_spec80_hi=lc.ci(b80)[1]))
TT = pd.DataFrame(thr_rows); TT.to_csv(os.path.join(TAB, 'T_fnr_fpr_thresholds.csv'), index=False)
R['thresholds'] = TT.set_index('model').to_dict('index')
print(TT.round(3).to_string())

# ------------------------------------------------------------------ C. paired comparisons
pair_rows = []
for a, b in itertools.combinations(MAIN, 2):
    pa, pb = oof['p_' + a].values, oof['p_' + b].values
    dl = lc.delong_test(y, pa, pb)
    ea = (pa >= .5) != y; eb = (pb >= .5) != y
    mc = lc.mcnemar_exact(ea, eb)
    fa = (pa < .5) & (y == 1); fb = (pb < .5) & (y == 1)
    mf = lc.mcnemar_exact(fa[y == 1], fb[y == 1])
    d = {}
    for k in ['brier', 'log_loss', 'ece', 'roc_auc', 'mcc']:
        diff = BS[a][k].values - BS[b][k].values
        lo, hi = lc.ci(diff)
        ptd = lc.binary_metrics(y, pa)[k] - lc.binary_metrics(y, pb)[k]
        pp = 2 * min(np.mean(diff <= 0), np.mean(diff >= 0))
        d.update({f'd_{k}': ptd, f'd_{k}_lo': lo, f'd_{k}_hi': hi, f'p_boot_{k}': min(pp, 1.0)})
    pair_rows.append(dict(model_a=a, model_b=b, auc_a=dl['auc1'], auc_b=dl['auc2'], delong_diff=dl['diff'],
                          delong_lo=dl['ci_lo'], delong_hi=dl['ci_hi'], delong_p=dl['p'],
                          mcnemar_err_only_a=mc['only_model1_wrong'], mcnemar_err_only_b=mc['only_model2_wrong'],
                          mcnemar_err_p=mc['p'], fn_only_a=mf['only_model1_wrong'], fn_only_b=mf['only_model2_wrong'],
                          mcnemar_fn_p=mf['p'], **d))
P = pd.DataFrame(pair_rows)
for c in ['delong_p', 'mcnemar_err_p', 'mcnemar_fn_p', 'p_boot_brier', 'p_boot_ece', 'p_boot_log_loss']:
    P[c + '_holm'] = lc.holm(P[c].values)
P.to_csv(os.path.join(TAB, 'T_pairwise_tests.csv'), index=False)
R['pairwise'] = P.to_dict('records')

# ------------------------------------------------------------------ D. calibration
def calib_stats(yy, pp):
    o = dict(ece_u5=lc.ece(yy, pp, 5), ece_u10=lc.ece(yy, pp, 10), ece_u15=lc.ece(yy, pp, 15),
             ece_q10=lc.ece(yy, pp, 10, 'quantile'), ece_q5=lc.ece(yy, pp, 5, 'quantile'))
    o.update(lc.calibration_slope_intercept(yy, pp))
    bd = lc.brier_decomposition(yy, pp, 10)
    o.update(brier_rel=bd['reliability'], brier_res=bd['resolution'], brier_unc=bd['uncertainty'],
             brier_resid=bd['decomposition_residual'])
    return o

def calib_boot(m):
    p = oof['p_' + m].values
    return m, calib_stats(y, p), pd.DataFrame([calib_stats(y[i], p[i]) for i in idx_s])

CB = Parallel(n_jobs=8)(delayed(calib_boot)(m) for m in ALL)
cal_rows = []; Rc = {}
for m, pt, bs in CB:
    r = dict(model=m); Rc[m] = {}
    for k, v in pt.items():
        lo, hi = lc.ci(bs[k]); r[k] = v; r[k + '_lo'] = lo; r[k + '_hi'] = hi
        Rc[m][k] = dict(est=v, ci95=[lo, hi])
    cal_rows.append(r)
C = pd.DataFrame(cal_rows); C.to_csv(os.path.join(TAB, 'T_calibration_CI.csv'), index=False)
R['calibration'] = Rc
R['calibration_notes'] = dict(primary='ECE, 10 equal-width bins on [0,1]', slope_clip='p clipped to [1e-3, 1-1e-3] before logit',
                             cal_in_the_large='intercept with slope fixed at 1 (offset logit p)')
# ECE overlap check
ececi = {m: Rm[m]['ece']['ci95_strat'] for m in MAIN}
pairs_ece = P[['model_a', 'model_b', 'd_ece', 'd_ece_lo', 'd_ece_hi', 'p_boot_ece', 'p_boot_ece_holm']]
R['ece_distinguishable_pairs'] = pairs_ece[(pairs_ece.d_ece_lo > 0) | (pairs_ece.d_ece_hi < 0)].to_dict('records')
print(C[['model', 'ece_u5', 'ece_u10', 'ece_u15', 'ece_q10', 'cal_slope', 'cal_slope_lo', 'cal_slope_hi', 'cal_in_the_large']].round(3).to_string())

# ------------------------------------------------------------------ E/F. random CV, Friedman, contrast
HAVE_RANDOM = os.path.exists(os.path.join(TAB, 'T_random_cv_pooled_per_repeat.csv'))
if HAVE_RANDOM:
    rf = pd.read_csv(os.path.join(TAB, 'T_random_cv_fold_metrics.csv'))
    rp = pd.read_csv(os.path.join(TAB, 'T_random_cv_pooled_per_repeat.csv'))
else:  # provisional run before 03 finishes: random-CV parts filled with NaN, rerun 04 afterwards
    print('WARNING: random CV not available yet - provisional run')
    rf = fm.assign(rep=0).copy(); rf[lc.HEADLINE] = np.nan; rp = rf.copy()
Rf = {}
for k, hib in [('roc_auc', True), ('brier', False), ('mcc', True), ('f1', True), ('log_loss', False), ('ece', False)]:
    if HAVE_RANDOM:
        M = rf.pivot_table(index=['rep', 'fold'], columns='model', values=k)[MAIN]
        Rf['random_' + k] = lc.friedman_nemenyi(M, hib)
    Ms = fm.pivot_table(index='fold', columns='model', values=k)[MAIN]
    Rf['spatial_' + k] = lc.friedman_nemenyi(Ms, hib)
R['friedman_nemenyi'] = Rf
R['friedman_caveat'] = ('Random-CV folds share training data across folds and repeats, so the 50 fold scores are not independent; '
                        'p-values are optimistic. Spatial version uses only 5 folds (low power).')
fr = pd.DataFrame([dict(test=k, chi2=v['chi2'], p=v['p'], cd=v['cd'], n_blocks=v['n_blocks'],
                        **{'rank_' + m: v['mean_ranks'][m] for m in MAIN}) for k, v in Rf.items()])
fr.to_csv(os.path.join(TAB, 'T_friedman_nemenyi.csv'), index=False)

cmp_rows = []; Rcmp = {}
for m in MAIN:
    r = dict(model=m)
    for k in ['roc_auc', 'mcc', 'brier', 'pr_auc', 'ece', 'log_loss', 'f1', 'fnr']:
        r[f'random_pooled_{k}_mean'] = rp[rp.model == m][k].mean(); r[f'random_pooled_{k}_sd'] = rp[rp.model == m][k].std()
        r[f'random_fold_{k}_mean'] = rf[rf.model == m][k].mean(); r[f'random_fold_{k}_sd'] = rf[rf.model == m][k].std()
        r[f'spatial_pooled_{k}'] = Rm[m][k]['est']
        r[f'spatial_fold_{k}_mean'] = fsum.loc[m, (k, 'mean')]; r[f'spatial_fold_{k}_sd'] = fsum.loc[m, (k, 'std')]
        r[f'optimism_{k}'] = r[f'random_pooled_{k}_mean'] - r[f'spatial_pooled_{k}']
    cmp_rows.append(r)
CMP = pd.DataFrame(cmp_rows); CMP.to_csv(os.path.join(TAB, 'T_random_vs_spatial.csv'), index=False)
R['random_vs_spatial'] = CMP.set_index('model').to_dict('index')

# ------------------------------------------------------------------ G. selection rule
elig = ['BLR', 'GPC']
key = [('brier', 1), ('log_loss', 1), ('roc_auc', -1), ('mcc', -1), ('ece', 1)]
order = sorted(elig, key=lambda m: tuple(s * Rm[m][k]['est'] for k, s in key))
sel = order[0]
pr = P[((P.model_a == 'BLR') & (P.model_b == 'GPC'))].iloc[0].to_dict()
crit = {k: {m: Rm[m][k]['est'] for m in elig} for k, _ in key}
winner_by = {k: (min if s == 1 else max)(elig, key=lambda m: Rm[m][k]['est']) for k, s in key}
best_all = {k: (min if s == 1 else max)(MAIN, key=lambda m: Rm[m][k]['est']) for k, s in key}
price = {k: Rm[sel][k]['est'] - Rm[best_all[k]][k]['est'] for k, _ in key}
# weighted-rank composite sensitivity (all 6 models; old framework adapted: no holdout exists any more)
rk = {}
metrics_for_rank = {'random_mcc': {m: CMP.set_index('model').loc[m, 'random_pooled_mcc_mean'] for m in MAIN},
                    'spatial_mcc': {m: Rm[m]['mcc']['est'] for m in MAIN},
                    'spatial_auc': {m: Rm[m]['roc_auc']['est'] for m in MAIN},
                    'spatial_brier': {m: -Rm[m]['brier']['est'] for m in MAIN},
                    'spatial_ece': {m: -Rm[m]['ece']['est'] for m in MAIN}}
ranks = {k: pd.Series(v).rank(ascending=False) for k, v in metrics_for_rank.items()}
weight_sets = {'old_like (MCC-heavy: rand MCC .20, spat MCC .65, Brier .10, ECE .05)': dict(random_mcc=.2, spatial_mcc=.65, spatial_brier=.1, spatial_ece=.05),
               'equal': dict(random_mcc=.2, spatial_mcc=.2, spatial_auc=.2, spatial_brier=.2, spatial_ece=.2),
               'probabilistic (Brier .5, ECE .25, AUC .25)': dict(spatial_brier=.5, spatial_ece=.25, spatial_auc=.25),
               'discrimination (AUC .5, MCC .5)': dict(spatial_auc=.5, spatial_mcc=.5)}
comp_rows = []
for nm, w in weight_sets.items():
    if not HAVE_RANDOM and 'random_mcc' in w: continue
    s = sum(ranks[k] * v for k, v in w.items())
    comp_rows.append(dict(weights=nm, **{m: float(s[m]) for m in MAIN}, best_overall=s.idxmin(),
                          best_bayesian=s[elig].idxmin()))
WR = pd.DataFrame(comp_rows); WR.to_csv(os.path.join(TAB, 'T_weighted_rank_sensitivity.csv'), index=False)
R['selection'] = dict(rule='Stage 1: eligible = models with a posterior predictive distribution (BLR, GPC). Stage 2: rank eligible '
                           'by spatial-CV pooled OOF Brier (primary), then log loss, ROC-AUC, MCC, ECE (lexicographic).',
                      selected=sel, ranking=order, criteria=crit, winner_by_criterion=winner_by,
                      brier_diff_BLR_minus_GPC=dict(est=pr['d_brier'], ci95=[pr['d_brier_lo'], pr['d_brier_hi']], p_boot=pr['p_boot_brier']),
                      logloss_diff_BLR_minus_GPC=dict(est=pr['d_log_loss'], ci95=[pr['d_log_loss_lo'], pr['d_log_loss_hi']]),
                      auc_diff_BLR_minus_GPC_delong=dict(est=pr['delong_diff'], ci95=[pr['delong_lo'], pr['delong_hi']], p=pr['delong_p']),
                      best_any_model_by_criterion=best_all, price_of_eligibility=price,
                      weighted_rank_sensitivity=WR.to_dict('records'))
print('SELECTED', sel, order, winner_by, best_all)

# ------------------------------------------------------------------ H. failure type
attr = pd.read_csv(PRIMARY_CSV)[['point_id', 'fail_type', 'year', 'area_m2']]
o2 = oof.merge(attr, on='point_id', how='left')
o2['ftype'] = o2.fail_type.where(o2.fail_type.isin(['Slide', 'Fall', 'Topple', 'Flow']), 'Other')
rng = np.random.default_rng(SEED + 7)
ft_rows = []
for ft in ['Slide', 'Fall', 'Topple', 'Flow', 'Other']:
    sub = o2[(o2.label == 1) & (o2.ftype == ft)]
    bidx = [rng.integers(0, len(sub), len(sub)) for _ in range(NB)]
    for m in MAIN:
        p = sub['p_' + m].values
        rec = np.mean(p >= .5); mp = p.mean()
        br = [np.mean(p[i] >= .5) for i in bidx]; bm = [p[i].mean() for i in bidx]
        ft_rows.append(dict(fail_type=ft, n=len(sub), model=m, recall=rec, recall_lo=lc.ci(br)[0], recall_hi=lc.ci(br)[1],
                            mean_p=mp, mean_p_lo=lc.ci(bm)[0], mean_p_hi=lc.ci(bm)[1]))
FT = pd.DataFrame(ft_rows); FT.to_csv(os.path.join(TAB, 'T_recall_by_failure_type.csv'), index=False)
R['failure_type'] = FT.to_dict('records')
R['failure_type_note'] = "'Other' = Unrecognized (6) + Complex (1). CIs: bootstrap within type (2000)."

# ------------------------------------------------------------------ I. sensitivity all151 + excluded 32
o151 = pd.read_csv(os.path.join(CACHE, 'oof_spatial_all151.csv')); y151 = o151.label.values
idx151 = lc.bootstrap_indices(y151, NB, SEED)
B151 = dict(Parallel(n_jobs=8)(delayed(lambda m: (m, lc.bootstrap_metric_samples(y151, o151['p_' + m].values, idx151)))(m) for m in MAIN))
s_rows = []; Rs = {}
for m in MAIN:
    pt = lc.binary_metrics(y151, o151['p_' + m].values); r = dict(model=m); Rs[m] = {}
    for k in lc.HEADLINE:
        lo, hi = lc.ci(B151[m][k]); r[k] = pt[k]; r[k + '_lo'] = lo; r[k + '_hi'] = hi
        Rs[m][k] = dict(est=pt[k], ci95_strat=[lo, hi])
    s_rows.append(r)
S = pd.DataFrame(s_rows); S.to_csv(os.path.join(TAB, 'T_spatial_oof_metrics_CI_stratboot_all151.csv'), index=False)
pd.DataFrame({k: [fmt(r[k], r[k + '_lo'], r[k + '_hi']) for r in s_rows] for k in lc.HEADLINE},
             index=MAIN).to_csv(os.path.join(TAB, 'T_headline_spatial_oof_pretty_all151.csv'))
R['sensitivity_all151_spatial_oof_pooled'] = Rs
# documented 119 subset scored within the all-151 run (same non-landslides) for like-for-like comparison
doc = o151.merge(pd.read_csv(ALL151_CSV)[['point_id', 'qc_class']], on='point_id')
mask = (doc.label == 0) | (doc.qc_class == 'documented')
R['sensitivity_all151_scored_on_documented_only'] = {m: lc.binary_metrics(doc.label[mask].values, doc['p_' + m][mask].values)
                                                     for m in MAIN}
ex = pd.read_csv(os.path.join(CACHE, 'excluded32_scored_by_fold_models.csv'))
ex_rows = []
for grp, sub in [('all_32', ex)] + list(ex.groupby('qc_class')):
    for m in MAIN:
        p = sub['p_' + m].values
        ex_rows.append(dict(group=grp, n=len(sub), model=m, mean_p=p.mean(), median_p=np.median(p), share_ge_0_5=np.mean(p >= .5)))
doc119 = o2[o2.label == 1]
for m in MAIN:
    ex_rows.append(dict(group='documented_119_OOF (reference)', n=len(doc119), model=m, mean_p=doc119['p_' + m].mean(),
                        median_p=doc119['p_' + m].median(), share_ge_0_5=np.mean(doc119['p_' + m] >= .5)))
    ex_rows.append(dict(group='nonlandslides_151_OOF (reference)', n=151, model=m, mean_p=o2[o2.label == 0]['p_' + m].mean(),
                        median_p=o2[o2.label == 0]['p_' + m].median(), share_ge_0_5=np.mean(o2[o2.label == 0]['p_' + m] >= .5)))
EX = pd.DataFrame(ex_rows); EX.to_csv(os.path.join(TAB, 'T_excluded32_scored_by_119_models.csv'), index=False)
R['excluded32_scored'] = EX.to_dict('records')
R['excluded32_note'] = ('Each excluded landslide is scored by the 119-trained spatial-fold model of its own fold '
                        '(that model never saw its fold; train points >=500 m away). max_slope_5x5_deg of excluded: '
                        f"min {ex.max_slope_5x5_deg.min():.2f}, median {ex.max_slope_5x5_deg.median():.2f}; "
                        f"n with max_slope_5x5 < 5 deg = {int((ex.max_slope_5x5_deg < 5).sum())}")
save_part('04_metrics', R)

# ------------------------------------------------------------------ figures
COL = ps.MODEL_COLORS; LAB = ps.MODEL_LABELS
# ROC + PR
fig, axs = plt.subplots(1, 2, figsize=(174 * ps.MM, 80 * ps.MM))
for m in MAIN:
    p = oof['p_' + m].values
    f, t, _ = roc_curve(y, p); pr_, rc_, _ = precision_recall_curve(y, p)
    a = Rm[m]['roc_auc']; b = Rm[m]['pr_auc']
    ls = '--' if m == 'RF-cal-iso' else '-'
    axs[0].plot(f, t, color=COL[m], ls=ls, lw=1, label=f"{LAB[m]}  {a['est']:.3f} ({a['ci95_strat'][0]:.3f}–{a['ci95_strat'][1]:.3f})")
    axs[1].plot(rc_, pr_, color=COL[m], ls=ls, lw=1, label=f"{LAB[m]}  {b['est']:.3f} ({b['ci95_strat'][0]:.3f}–{b['ci95_strat'][1]:.3f})")
axs[0].plot([0, 1], [0, 1], color='#999999', lw=0.6, ls=':')
axs[1].axhline(y.mean(), color='#999999', lw=0.6, ls=':')
axs[0].set_xlabel('False-positive rate (1 − specificity)'); axs[0].set_ylabel('True-positive rate (sensitivity)')
axs[1].set_xlabel('Recall (sensitivity)'); axs[1].set_ylabel('Precision')
axs[0].legend(title='ROC-AUC (95% CI)', loc='lower right', fontsize=6, title_fontsize=6.5)
axs[1].legend(title='PR-AUC (95% CI)', loc='lower left', fontsize=6, title_fontsize=6.5)
axs[1].text(0.97, y.mean() - 0.015, f'prevalence = {y.mean():.2f}', ha='right', va='top', fontsize=6, color='#666666')
for ax, l in zip(axs, ['(a)', '(b)']):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect('equal'); ps.panel_letter(ax, l)
fig.tight_layout(); ps.save(fig, 'Fig_ROC_PR_spatialOOF')

# reliability diagrams (6 panels)
fig = plt.figure(figsize=(174 * ps.MM, 118 * ps.MM))
gs = fig.add_gridspec(5, 3, height_ratios=[3, 1, 0.55, 3, 1], hspace=0.12, wspace=0.28)
edges = np.linspace(0, 1, 11)
for i, m in enumerate(MAIN):
    r, c = divmod(i, 3)
    ax = fig.add_subplot(gs[3 * r, c]); axh = fig.add_subplot(gs[3 * r + 1, c], sharex=ax)
    p = oof['p_' + m].values
    bi = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    xs, ys, lo, hi, ns = [], [], [], [], []
    for b in range(10):
        mk = bi == b
        if mk.sum() == 0: continue
        bt = []
        for idx in idx_s[:NB]:
            mm = bi[idx] == b
            if mm.any(): bt.append(y[idx][mm].mean())
        xs.append(p[mk].mean()); ys.append(y[mk].mean()); ns.append(mk.sum())
        l_, h_ = lc.ci(bt); lo.append(l_); hi.append(h_)
    xs, ys, lo, hi = map(np.array, (xs, ys, lo, hi))
    ax.fill_between(xs, lo, hi, color=COL[m], alpha=0.2, lw=0)
    ax.plot([0, 1], [0, 1], color='#999999', lw=0.6, ls=':')
    ax.plot(xs, ys, 'o-', color=COL[m], ms=2.5, lw=0.9)
    e = Rm[m]['ece']; cs = Rc[m]['cal_slope']
    ax.text(0.03, 0.97, f"({'abcdef'[i]}) {LAB[m]}\nECE = {e['est']:.3f} ({e['ci95_strat'][0]:.3f}–{e['ci95_strat'][1]:.3f})\n"
                        f"slope = {cs['est']:.2f} ({cs['ci95'][0]:.2f}–{cs['ci95'][1]:.2f})",
            transform=ax.transAxes, va='top', fontsize=6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    if c == 0: ax.set_ylabel('Observed fraction')
    plt.setp(ax.get_xticklabels(), visible=False)
    axh.hist(p, bins=edges, color=COL[m], alpha=0.8, lw=0)
    axh.set_ylabel('n' if c == 0 else ''); axh.tick_params(labelsize=6)
    axh.set_xlabel('Predicted probability (spatial OOF)', fontsize=7)
ps.save(fig, 'Fig_reliability_diagrams')

# FNR / FPR comparison
fig, axs = plt.subplots(1, 2, figsize=(174 * ps.MM, 62 * ps.MM), sharey=True)
xx = np.arange(len(MAIN))
for ax, (lab_, sets) in zip(axs, [('Threshold 0.5', [('fnr', 'FNR'), ('fpr', 'FPR')]),
                                   ('Youden threshold (chosen in training folds)', None)]):
    for j, m in enumerate(MAIN):
        if sets:
            vals = [(Rm[m]['fnr']['est'], *Rm[m]['fnr']['ci95_strat']), (Rm[m]['fpr']['est'], *Rm[m]['fpr']['ci95_strat'])]
        else:
            t = R['thresholds'][m]
            vals = [(t['fnr_youden'], t['fnr_youden_lo'], t['fnr_youden_hi']), (t['fpr_youden'], t['fpr_youden_lo'], t['fpr_youden_hi'])]
        for k, (v, lo, hi) in enumerate(vals):
            xpos = j + (-0.17 if k == 0 else 0.17)
            ax.bar(xpos, v, width=0.32, color=COL[m], alpha=1.0 if k == 0 else 0.45, edgecolor=COL[m], lw=0.6,
                   hatch=None if k == 0 else '////')
            ax.errorbar(xpos, v, yerr=[[v - lo], [hi - v]], color='black', lw=0.6, capsize=1.5)
    ax.set_xticks(xx); ax.set_xticklabels([LAB[m] for m in MAIN], rotation=30, ha='right')
    ax.text(0.02, 0.98, lab_, transform=ax.transAxes, va='top', fontsize=6.5)
axs[0].set_ylabel('Rate (pooled spatial OOF)')
from matplotlib.patches import Patch
axs[1].legend(handles=[Patch(facecolor='#777777', label='False-negative rate (missed landslides)'),
                       Patch(facecolor='#cccccc', hatch='////', edgecolor='#777777', label='False-positive rate')],
              loc='upper right', fontsize=6, bbox_to_anchor=(1.0, 0.9))
axs[0].set_ylim(0, 0.85)
ps.panel_letter(axs[0], '(a)'); ps.panel_letter(axs[1], '(b)')
fig.tight_layout(); ps.save(fig, 'Fig_FNR_FPR')

# random vs spatial
fig, axs = plt.subplots(1, 3, figsize=(174 * ps.MM, 58 * ps.MM))
for ax, (k, nm) in zip(axs, [('mcc', 'MCC'), ('roc_auc', 'ROC-AUC'), ('brier', 'Brier score')]):
    for j, m in enumerate(MAIN):
        rv = CMP.set_index('model').loc[m]
        ax.errorbar(j - 0.22, rv[f'random_fold_{k}_mean'], yerr=rv[f'random_fold_{k}_sd'], fmt='s', color='#777777',
                    ms=3.2, mfc='white', lw=0.7, capsize=1.5, label='Random CV, fold mean ± SD (n = 50)' if j == 0 else None)
        ax.errorbar(j, rv[f'spatial_fold_{k}_mean'], yerr=rv[f'spatial_fold_{k}_sd'], fmt='o', color=COL[m],
                    ms=3.2, mfc='white', lw=0.7, capsize=1.5, label='Spatial CV, fold mean ± SD (n = 5)' if j == 0 else None)
        s = Rm[m][k]
        ax.errorbar(j + 0.22, s['est'], yerr=[[s['est'] - s['ci95_strat'][0]], [s['ci95_strat'][1] - s['est']]],
                    fmt='D', color=COL[m], ms=3.0, lw=0.7, capsize=1.5, label='Spatial CV, pooled OOF (95% CI)' if j == 0 else None)
    ax.set_xticks(range(len(MAIN))); ax.set_xticklabels([LAB[m] for m in MAIN], rotation=35, ha='right', fontsize=6)
    ax.set_ylabel(nm)
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.02))
for ax, l in zip(axs, ['(a)', '(b)', '(c)']): ps.panel_letter(ax, l)
fig.tight_layout(rect=(0, 0.07, 1, 1)); ps.save(fig, 'Fig_random_vs_spatial_CV')
print('done 04')

