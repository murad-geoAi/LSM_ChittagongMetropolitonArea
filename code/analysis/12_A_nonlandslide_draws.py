"""12 (A) Non-landslide sampling sensitivity.
Each of the 20 package draws (random / terrain_matched x replicate 1-10, nonlandslide_replicates.csv) is
paired with the 119 documented landslides (label==1 rows of modelling_table_qc119.csv, in their primary
order) and run through the same 5-model buffered spatial CV. The full-data GPC is refit per draw and
predicts the 94,022-cell grid (map fits restricted to GPC). Fold and exclusion columns come with each
draw and the >= 500 m train-test separation is re-verified per draw."""
import os, time, importlib, itertools
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from joblib import Parallel, delayed
import lsm_core as lc
su = importlib.import_module('10_sens_util')

t0 = time.time()
prim = su.primary_raw()
L = prim[prim.label == 1].copy()
R = pd.read_csv(su.REPL_CSV)
need = ['spatial_fold', 'block_id', 'exclude_from_training_when_testing_fold']
assert all(c in R.columns for c in need) and R[need].notna().all().all()
cols = list(R.columns)
draws = [(s, r) for s in ('random', 'terrain_matched') for r in range(1, 11)]


def draw_table(s, r):
    N = R[(R.strategy == s) & (R.replicate == r)]
    return pd.concat([L[cols], N[cols]], ignore_index=True)


# ---------------------------------------------------------------- CV per draw
rows, checks = [], []
for s, r in draws:
    tag = f'A_{s}_r{r:02d}'
    raw = draw_table(s, r)
    df, lmap = su.prep(raw)
    sp, comp, dmin = su.check_splits(df)
    if (s, r) == ('random', 1):
        same_order = list(df.point_id) == list(prim.point_id)
    n_neg = int((df.label == 0).sum())
    lev = sorted(df.lulc_grp.unique().tolist())
    ncols = len(lc.transformed_feature_names(su.F, df))
    oof, met, _ = su.cv_run(df, tag=tag)
    checks.append(dict(strategy=s, replicate=r, n_landslides=int(df.label.sum()), n_nonlandslides=n_neg,
                       min_train_test_distance_m=dmin, lulc_levels=';'.join(map(str, lev)), n_model_columns=ncols,
                       train_L_min=int(comp.train_landslides.min()), train_NL_min=int(comp.train_nonlandslides.min()),
                       test_L_min=int(comp.test_landslides.min()),
                       nl_slope_median=float(df.loc[df.label == 0, 'slope_deg'].median()),
                       nl_elev_median=float(df.loc[df.label == 0, 'elevation_m'].median()),
                       slope_only_auc=float(roc_auc_score(df.label, df.slope_deg)),
                       elevation_only_auc=float(roc_auc_score(df.label, df.elevation_m))))
    for m in su.MODELS5:
        rows.append(dict(strategy=s, replicate=r, model=m, n_nonlandslides=n_neg, **met.loc[m, su.METRICS].to_dict()))
    print(tag, 'dmin', round(dmin), 'nneg', n_neg, met.loc['GPC', ['roc_auc', 'brier']].round(3).tolist(),
          't', round(time.time() - t0), flush=True)
print('random r1 has primary row order:', same_order)
M = pd.DataFrame(rows); C = pd.DataFrame(checks)
M.to_csv(os.path.join(su.TAB, 'S_A_draws_metrics_long.csv'), index=False)
C.to_csv(os.path.join(su.TAB, 'S_A_draws_checks_descriptives.csv'), index=False)

# summary per strategy x model x metric
summ = (M.melt(id_vars=['strategy', 'replicate', 'model'], value_vars=su.METRICS, var_name='metric')
        .groupby(['strategy', 'model', 'metric'])['value'].agg(['mean', 'std', 'min', 'max']).reset_index())
summ.columns = ['strategy', 'model', 'metric', 'mean', 'sd', 'min', 'max']
prim_met = pd.DataFrame(su.json.load(open(os.path.join(su.SPARTS, '11_baseline.json')))['metrics']).T
summ['primary_value'] = [prim_met.loc[m, k] for m, k in zip(summ.model, summ.metric)]
summ.to_csv(os.path.join(su.TAB, 'S_A_strategy_summary.csv'), index=False)

# random vs terrain-matched contrast (mean TM - mean random)
w = summ.pivot_table(index=['model', 'metric'], columns='strategy', values=['mean', 'sd', 'min', 'max'])
con = pd.DataFrame({'random_mean': w[('mean', 'random')], 'random_sd': w[('sd', 'random')],
                    'random_min': w[('min', 'random')], 'random_max': w[('max', 'random')],
                    'tm_mean': w[('mean', 'terrain_matched')], 'tm_sd': w[('sd', 'terrain_matched')],
                    'tm_min': w[('min', 'terrain_matched')], 'tm_max': w[('max', 'terrain_matched')]})
con['tm_minus_random'] = con.tm_mean - con.random_mean
# Welch t (descriptive only; draws are not independent samples of a population of designs)
pv = []
for (m, k) in con.index:
    a = M[(M.model == m) & (M.strategy == 'random')][k]; b = M[(M.model == m) & (M.strategy == 'terrain_matched')][k]
    pv.append(stats.ttest_ind(b, a, equal_var=False).pvalue)
con['welch_p_descriptive'] = pv
con.reset_index().to_csv(os.path.join(su.TAB, 'S_A_random_vs_terrain_contrast.csv'), index=False)

# ---------------------------------------------------------------- selection rule + ordering stability
sel_rows = []
for (s, r), g in M.groupby(['strategy', 'replicate']):
    met = g.set_index('model')
    win, by = su.selection_rule(met)
    ordB = ' < '.join(met.sort_values('brier').index)            # best first
    ordA = ' > '.join(met.sort_values('roc_auc', ascending=False).index)
    rkB = met.brier.rank(method='min'); rkA = met.roc_auc.rank(ascending=False, method='min')
    d = dict(strategy=s, replicate=r, selected=win, decided_by=by,
             gpc_better_brier=bool(met.loc['GPC', 'brier'] < met.loc['BLR', 'brier']),
             gpc_better_logloss=bool(met.loc['GPC', 'log_loss'] < met.loc['BLR', 'log_loss']),
             gpc_better_auc=bool(met.loc['GPC', 'roc_auc'] > met.loc['BLR', 'roc_auc']),
             gpc_better_mcc=bool(met.loc['GPC', 'mcc'] > met.loc['BLR', 'mcc']),
             gpc_better_ece=bool(met.loc['GPC', 'ece'] < met.loc['BLR', 'ece']),
             gpc_minus_blr_brier=float(met.loc['GPC', 'brier'] - met.loc['BLR', 'brier']),
             gpc_minus_blr_auc=float(met.loc['GPC', 'roc_auc'] - met.loc['BLR', 'roc_auc']),
             order_by_brier=ordB, order_by_auc=ordA,
             best_by_brier=met.brier.idxmin(), best_by_auc=met.roc_auc.idxmax(),
             best_rf_family_beats_gpc_brier=bool(min(met.loc['RF', 'brier'], met.loc['RF-cal-sig', 'brier']) < met.loc['GPC', 'brier']),
             best_rf_family_beats_gpc_auc=bool(max(met.loc['RF', 'roc_auc'], met.loc['RF-cal-sig', 'roc_auc']) > met.loc['GPC', 'roc_auc']))
    for m in su.MODELS5:
        d[f'rank_brier_{m}'] = int(rkB[m]); d[f'rank_auc_{m}'] = int(rkA[m])
    sel_rows.append(d)
S = pd.DataFrame(sel_rows); S.to_csv(os.path.join(su.TAB, 'S_A_selection_rule_ordering_by_draw.csv'), index=False)
print(S[['strategy', 'replicate', 'selected', 'decided_by', 'order_by_brier']].to_string())

# ---------------------------------------------------------------- GPC full-data maps per draw
grid_cache = {}


def map_draw(s, r):
    fn = os.path.join(su.SCACHE, f'map_A_{s}_r{r:02d}_GPC.npz')
    if os.path.exists(fn):
        return fn
    raw = draw_table(s, r); df, lmap = su.prep(raw)
    grid = su.load_grid(lmap)
    mp = lc.fit_final_and_map(df, su.F, grid, models=('GPC',))['GPC']
    a = mp['arrays']
    np.savez_compressed(fn, p_mean=a['p_mean'].astype(np.float32), epi_sd=a['epi_sd'].astype(np.float32),
                        latent_sd=a['latent_sd'].astype(np.float32), kernel=str(mp['model'].info['kernel']),
                        lml=mp['model'].info['log_marginal_likelihood'])
    return fn


fns = Parallel(n_jobs=4)(delayed(map_draw)(s, r) for s, r in draws)
P = {}; E = {}; K = {}
for (s, r), fn in zip(draws, fns):
    z = np.load(fn); P[(s, r)] = z['p_mean'].astype(float); E[(s, r)] = z['epi_sd'].astype(float)
    K[(s, r)] = (str(z['kernel']), float(z['lml']))
pd.DataFrame([dict(strategy=s, replicate=r, kernel=K[(s, r)][0], log_marginal_likelihood=K[(s, r)][1],
                   grid_p_median=float(np.median(P[(s, r)])), grid_p_mean=float(np.mean(P[(s, r)])),
                   pct_area_p_ge_0_6=float(np.mean(P[(s, r)] >= 0.6) * 100),
                   pct_area_p_lt_0_2=float(np.mean(P[(s, r)] < 0.2) * 100),
                   grid_episd_median=float(np.median(E[(s, r)])))
              for s, r in draws]).to_csv(os.path.join(su.TAB, 'S_A_GPC_map_per_draw.csv'), index=False)
gp_primary = np.load(os.path.join(su.SCACHE, 'map_primary_GPC.npz'))['p_mean']
print('random r1 map vs primary max abs', float(np.max(np.abs(P[('random', 1)] - gp_primary))))

# per-cell SD across draws
cell_rows = []
stack = {}
for grp, keys in [('random', [d for d in draws if d[0] == 'random']),
                  ('terrain_matched', [d for d in draws if d[0] == 'terrain_matched']), ('all20', draws)]:
    A = np.vstack([P[k] for k in keys]); sd = A.std(0, ddof=1); mu = A.mean(0)
    Ae = np.vstack([E[k] for k in keys]); sde = Ae.std(0, ddof=1)
    stack[grp] = (mu, sd)
    cell_rows.append(dict(group=grp, n_maps=len(keys), cell_sd_p_mean=float(sd.mean()), cell_sd_p_median=float(np.median(sd)),
                          cell_sd_p_p95=float(np.quantile(sd, .95)), cell_sd_p_max=float(sd.max()),
                          cell_range_p_median=float(np.median(A.max(0) - A.min(0))),
                          cell_sd_episd_mean=float(sde.mean()), cell_sd_episd_median=float(np.median(sde)),
                          cell_sd_episd_p95=float(np.quantile(sde, .95)),
                          mean_map_p_median=float(np.median(mu)),
                          pct_cells_class_disagree_any=float(np.mean(np.ptp(np.vstack([lc.classify(P[k], su.FIXED_BREAKS) for k in keys]), 0) > 0) * 100)))
np.savez_compressed(os.path.join(su.SCACHE, 'map_A_cell_mean_sd.npz'),
                    **{f'{g}_{w}': v.astype(np.float32) for g, (mu, sd) in stack.items() for w, v in (('mean', mu), ('sd', sd))})

# pairwise agreement
rk = {k: stats.rankdata(P[k]) for k in draws}
cl = {k: lc.classify(P[k], su.FIXED_BREAKS) for k in draws}
pair_rows = []
for a, b in itertools.combinations(draws, 2):
    rho = float(np.corrcoef(rk[a], rk[b])[0, 1])
    kap = float(cohen_kappa_score(cl[a], cl[b])); kapw = float(cohen_kappa_score(cl[a], cl[b], weights='linear'))
    typ = 'within_random' if a[0] == b[0] == 'random' else ('within_terrain_matched' if a[0] == b[0] else 'between')
    pair_rows.append(dict(draw_a=f'{a[0]}_{a[1]}', draw_b=f'{b[0]}_{b[1]}', pair_type=typ, spearman_p=rho,
                          kappa_fixed_class=kap, kappa_linear_fixed_class=kapw,
                          pct_cells_change_class=float(np.mean(cl[a] != cl[b]) * 100),
                          mad_p=float(np.mean(np.abs(P[a] - P[b])))))
PR = pd.DataFrame(pair_rows); PR.to_csv(os.path.join(su.TAB, 'S_A_GPC_map_pairwise.csv'), index=False)
ps_ = PR.groupby('pair_type')[['spearman_p', 'kappa_fixed_class', 'kappa_linear_fixed_class', 'pct_cells_change_class', 'mad_p']].agg(['mean', 'min', 'max'])
ps_.columns = [f'{a}_{b}' for a, b in ps_.columns]
CS = pd.DataFrame(cell_rows).set_index('group')
out = CS.join(ps_.rename(index={'within_random': 'random', 'within_terrain_matched': 'terrain_matched', 'between': 'between_strategies'}), how='outer')
out.reset_index().rename(columns={'index': 'group'}).to_csv(os.path.join(su.TAB, 'S_A_GPC_map_agreement_summary.csv'), index=False)
print(out.T.to_string())

su.save_part('12_A', dict(checks=C.to_dict('records'), random_r1_same_row_order_as_primary=same_order,
                          random_r1_map_vs_primary_max_abs=float(np.max(np.abs(P[('random', 1)] - gp_primary))),
                          runtime_s=time.time() - t0))
print('done', time.time() - t0)
