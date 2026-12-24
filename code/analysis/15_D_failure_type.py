"""15 (D) Failure type.
(i) OOF recall at 0.5 by recorded failure type, every model of the primary run, Wilson 95% CI (plus the
    core within-type bootstrap CI from T_recall_by_failure_type.csv where available), and grouped
    slides+flows / falls+topples.
(ii) Type-specific models: slides+flows (54+13 = 67) vs all 151 non-landslides; falls+topples (31+14 = 45)
    vs all 151 non-landslides; same buffered spatial CV, 5 models. The pooled (primary) model's OOF is
    scored on the same rows for a like-for-like comparison. GPC grouped permutation importance
    (lsm_core.grouped_permutation_importance, 30 repeats, seed 20261108, as in 07) and full-grid
    GPC map Spearman between type-specific and pooled models."""
import os, time, importlib
import numpy as np, pandas as pd
from scipy import stats
import lsm_core as lc
su = importlib.import_module('10_sens_util')

t0 = time.time()
raw = su.primary_raw(); dfp, lmap0 = su.prep(raw)
oof0 = pd.read_csv(os.path.join(su.SCACHE, 'oof_primary.csv'))
ft = raw.set_index('point_id').fail_type
o = oof0.copy(); o['fail_type'] = o.point_id.map(ft)
core = pd.read_csv(os.path.join(su.TAB, 'T_recall_by_failure_type.csv'))
core_oof = pd.read_csv(os.path.join(su.CACHE, 'oof_spatial_qc119.csv'))

# ---------------------------------------------------------------- (i) recall by type
groups = {'Slide': ['Slide'], 'Fall': ['Fall'], 'Topple': ['Topple'], 'Flow': ['Flow'],
          'Other (Unrecognized 6 + Complex 1)': ['Unrecognized', 'Complex'],
          'Slides+flows': ['Slide', 'Flow'], 'Falls+topples': ['Fall', 'Topple'], 'All 119': None}
rrows = []
for g, types in groups.items():
    sub = o[(o.label == 1) & (o.fail_type.isin(types) if types else (o.label == 1))]
    for m in list(su.MODELS5) + ['RF-cal-iso']:
        p = (sub['p_' + m] if m in su.MODELS5 else core_oof.set_index('point_id').loc[sub.point_id, 'p_' + m]).values
        k = int(np.sum(p >= .5)); n = len(p); lo, hi = su.wilson(k, n)
        cname = 'Other' if g.startswith('Other') else g
        cr = core[(core.fail_type == cname) & (core.model == m)]
        rrows.append(dict(fail_type_group=g, n=n, model=m, detected=k, recall=k / n, wilson_lo=lo, wilson_hi=hi,
                          boot_lo_core=(float(cr.recall_lo.iloc[0]) if len(cr) else np.nan),
                          boot_hi_core=(float(cr.recall_hi.iloc[0]) if len(cr) else np.nan),
                          mean_oof_p=float(np.mean(p))))
RR = pd.DataFrame(rrows); RR.to_csv(os.path.join(su.TAB, 'S_D_recall_by_failure_type.csv'), index=False)
# chi-square / Fisher test of recall across the 4 main types per model (descriptive)
trows = []
for m in list(su.MODELS5) + ['RF-cal-iso']:
    sub = RR[(RR.model == m) & RR.fail_type_group.isin(['Slide', 'Fall', 'Topple', 'Flow'])]
    tab = np.column_stack([sub.detected, sub.n - sub.detected])
    chi, p, dof, _ = stats.chi2_contingency(tab)
    sf = RR[(RR.model == m) & RR.fail_type_group.isin(['Slides+flows', 'Falls+topples'])]
    tab2 = np.column_stack([sf.detected, sf.n - sf.detected])
    trows.append(dict(model=m, chi2_4types=chi, p_4types=p, dof=dof,
                      fisher_p_slidesflows_vs_fallstopples=stats.fisher_exact(tab2)[1]))
pd.DataFrame(trows).to_csv(os.path.join(su.TAB, 'S_D_recall_type_tests.csv'), index=False)
print(RR[RR.model.isin(['GPC', 'RF'])].round(3).to_string())

# ---------------------------------------------------------------- (ii) type-specific models
specs = {'slides_flows': ['Slide', 'Flow'], 'falls_topples': ['Fall', 'Topple']}
mrows, comp_rows, perm_rows = [], [], []
grid = None; maps = {}
z0 = np.load(os.path.join(su.SCACHE, 'map_primary_GPC.npz'))
for name, types in specs.items():
    rawt = raw[(raw.label == 0) | raw.fail_type.isin(types)].reset_index(drop=True)
    df, lmap = su.prep(rawt)
    sp, comp, dmin = su.check_splits(df); assert dmin >= 500
    comp.insert(0, 'model_set', name); comp_rows.append(comp)
    print(name, int(df.label.sum()), lmap, '\n', comp.to_string(), flush=True)
    fn = os.path.join(su.SCACHE, f'oof_D_{name}.csv')
    cv = lc.run_spatial_cv(df, su.F, models=su.MODELS5, youden=False, keep_models=True, n_jobs=8)
    cv['oof'].to_csv(fn, index=False); cv['info'].to_csv(os.path.join(su.SCACHE, f'info_D_{name}.csv'), index=False)
    met = cv['metrics']
    rows_pooled = oof0.point_id.isin(df.point_id).values
    metp = su.metrics_from_oof(oof0, rows=rows_pooled)
    for m in su.MODELS5:
        mrows.append(dict(model_set=name, n_landslides=int(df.label.sum()), n_nonlandslides=int((df.label == 0).sum()),
                          model=m, source='type-specific model', **met.loc[m, su.METRICS].to_dict()))
        mrows.append(dict(model_set=name, n_landslides=int(df.label.sum()), n_nonlandslides=int((df.label == 0).sum()),
                          model=m, source='pooled 119 model scored on same rows', **metp.loc[m, su.METRICS].to_dict()))
        # paired bootstrap type-specific - pooled on the same rows
        ref = oof0[rows_pooled].set_index('point_id').loc[df.point_id]
        bd = su.paired_boot_delta(df.label.values, ref['p_' + m].values, cv['oof']['p_' + m].values)
        mrows[-2].update({f'delta_vs_pooled_{k}': bd[k]['delta'] for k in bd})
        mrows[-2].update({f'delta_vs_pooled_{k}_lo': bd[k]['lo'] for k in bd})
        mrows[-2].update({f'delta_vs_pooled_{k}_hi': bd[k]['hi'] for k in bd})
    print(met[['roc_auc', 'brier', 'mcc']].round(3), metp[['roc_auc', 'brier', 'mcc']].round(3), flush=True)
    # GPC grouped permutation importance under spatial CV
    pi, b0 = lc.grouped_permutation_importance(cv['models'], df, 'GPC', lc.factor_columns(su.F), cv['splits'], 30, lc.MASTER_SEED)
    pi.insert(0, 'model_set', name); perm_rows.append(pi)
    # full-data GPC map
    fnm = os.path.join(su.SCACHE, f'map_D_{name}_GPC.npz')
    if not os.path.exists(fnm):
        g = su.load_grid(lmap)
        mp = lc.fit_final_and_map(df, su.F, g, models=('GPC',))['GPC']; a = mp['arrays']
        np.savez_compressed(fnm, p_mean=a['p_mean'], epi_sd=a['epi_sd'], latent_sd=a['latent_sd'],
                            kernel=str(mp['model'].info['kernel']))
    maps[name] = np.load(fnm)
    del cv
pd.DataFrame(mrows).to_csv(os.path.join(su.TAB, 'S_D_type_specific_metrics.csv'), index=False)
pd.concat(comp_rows).to_csv(os.path.join(su.TAB, 'S_D_type_specific_fold_composition.csv'), index=False)
PI = pd.concat(perm_rows)
PS = PI.groupby(['model_set', 'factor'])[['d_auc', 'd_brier']].agg(['mean', 'std']).reset_index()
PS.columns = ['model_set', 'factor', 'd_auc_mean', 'd_auc_sd', 'd_brier_mean', 'd_brier_sd']
pooled = pd.read_csv(os.path.join(su.TAB, 'T_grouped_permutation_importance_summary.csv'))
pooled = pooled[pooled.model == 'GPC'].drop(columns='model'); pooled.insert(0, 'model_set', 'pooled_119 (core 07)')
PS = pd.concat([pooled, PS], ignore_index=True)
PS['rank_auc'] = PS.groupby('model_set').d_auc_mean.rank(ascending=False, method='min')
PS['rank_brier'] = PS.groupby('model_set').d_brier_mean.rank(ascending=False, method='min')
PS.to_csv(os.path.join(su.TAB, 'S_D_GPC_permutation_importance_by_type.csv'), index=False)
W = PS.pivot(index='factor', columns='model_set', values='rank_auc')
rk = []
sets = list(W.columns)
for i in range(len(sets)):
    for j in range(i + 1, len(sets)):
        a, b = sets[i], sets[j]
        rk.append(dict(set_a=a, set_b=b, spearman_rank_auc=float(stats.spearmanr(W[a], W[b])[0]),
                       kendall_tau=float(stats.kendalltau(W[a], W[b])[0]),
                       top5_a=';'.join(W[a].sort_values().index[:5]), top5_b=';'.join(W[b].sort_values().index[:5])))
print(W.sort_values('pooled_119 (core 07)').to_string())
# map comparisons
mc = []
for a, za, b, zb in [('pooled_119', z0, 'slides_flows', maps['slides_flows']), ('pooled_119', z0, 'falls_topples', maps['falls_topples']),
                     ('slides_flows', maps['slides_flows'], 'falls_topples', maps['falls_topples'])]:
    r = su.map_compare(za['p_mean'], zb['p_mean'], za['epi_sd'], zb['epi_sd'])
    mc.append(dict(map_a=a, map_b=b, **r))
MC = pd.DataFrame(mc); MC.to_csv(os.path.join(su.TAB, 'S_D_type_specific_map_agreement.csv'), index=False)
pd.DataFrame(rk).to_csv(os.path.join(su.TAB, 'S_D_importance_rank_agreement.csv'), index=False)
print(pd.DataFrame(rk).to_string()); print(MC.T.to_string())
su.save_part('15_D', dict(kernels={k: str(v['kernel']) for k, v in maps.items()}, runtime_s=time.time() - t0))
print('done', time.time() - t0)
