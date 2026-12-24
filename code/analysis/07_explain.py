"""07 Explainability of the deployed model: KernelSHAP (probability and latent/log-odds), factor-level
aggregation, grouped permutation importance under spatial CV, SHAP stability across fold models,
dependence/PDP plots."""
import os, json, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'  # 1 BLAS thread per worker
import numpy as np, pandas as pd
import shap
from joblib import Parallel, delayed
from scipy import stats
import lsm_core as lc
from common import *
import plotstyle as ps
import matplotlib.pyplot as plt
import joblib
warnings.filterwarnings('ignore')

R = {}
NS = 2084; NS_FOLD = 1024; KBG = 50; NPERM = 30
F = features()
df, lmap = load_primary('qc119')
sel = json.load(open(os.path.join(PARTS, '04_metrics.json')))['selection']['selected']
finals = joblib.load(os.path.join(CACHE, 'final_models_qc119.joblib'))
folds = joblib.load(os.path.join(CACHE, 'fold_models_qc119.joblib'))
colnames = lc.transformed_feature_names(F, df)
factors = list(dict.fromkeys(lc.factor_of_column(c) for c in colnames))
col_fac = np.array([lc.factor_of_column(c) for c in colnames])

def _batched(f, B=20000):  # avoid building huge kernel matrices (KernelSHAP evaluates ~nsamples x |bg| rows)
    return lambda Z: np.concatenate([f(Z[i:i + B]) for i in range(0, len(Z), B)])

def fns(fm):
    clf = fm.est.named_steps['clf']
    if isinstance(clf, lc.BayesianLogisticLaplace):
        return _batched(lambda Z: clf.predict_proba(Z)[:, 1]), _batched(lambda Z: clf.latent(Z)[0])
    return _batched(lambda Z: clf.predict_proba(Z)[:, 1]), _batched(lambda Z: lc.gpc_latent(clf, Z)[0])

def _chunk(fm, Zbg, Zx, which, ns, seed):
    np.random.seed(seed)
    f = fns(fm)[0 if which == 'prob' else 1]
    ex = shap.KernelExplainer(f, Zbg)
    return ex.shap_values(Zx, nsamples=ns, l1_reg=False, silent=True), float(ex.expected_value)

def kernel_shap(fm, dtrain, dexplain, which, ns, seed):
    pre = fm.est.named_steps['prep']
    Zt = pre.transform(dtrain[F]); Zx = pre.transform(dexplain[F])
    bg = shap.kmeans(Zt, KBG)
    ch = np.array_split(np.arange(len(Zx)), 16)
    out = Parallel(n_jobs=8)(delayed(_chunk)(fm, bg, Zx[c], which, ns, seed + i) for i, c in enumerate(ch))
    sv = np.vstack([o[0] for o in out]); ev = out[0][1]
    return sv, ev, Zx

def to_factor(sv):
    return pd.DataFrame({f: sv[:, col_fac == f].sum(1) for f in factors})

fm = finals[sel]
SV = {}
for which in ('prob', 'latent'):
    sv, ev, Zx = kernel_shap(fm, df, df, which, NS, lc.MASTER_SEED)
    pred = fns(fm)[0 if which == 'prob' else 1](Zx)
    R[f'shap_{which}_expected_value'] = ev
    R[f'shap_{which}_additivity_maxabs'] = float(np.abs(sv.sum(1) + ev - pred).max())
    SV[which] = sv
    pd.DataFrame(sv, columns=colnames).assign(point_id=df.point_id.values).to_csv(os.path.join(CACHE, f'shap_{sel}_{which}_columns.csv'), index=False)
SF = to_factor(SV['prob']); SFl = to_factor(SV['latent'])
SF.assign(point_id=df.point_id.values).to_csv(os.path.join(TAB, f'T_shap_{sel}_prob_factor_level_per_point.csv'), index=False)
imp = pd.DataFrame({'mean_abs_shap_prob': SF.abs().mean(), 'mean_abs_shap_latent': SFl.abs().mean()})
imp['rank_shap_prob'] = imp.mean_abs_shap_prob.rank(ascending=False)
imp['rank_shap_latent'] = imp.mean_abs_shap_latent.rank(ascending=False)
R['shap_settings'] = dict(model=sel, explainer='shap.KernelExplainer', output=['predictive probability pi_bar', 'latent mean (log-odds scale)'],
                          background=f'shap.kmeans of the {len(df)} training points in model input space, k = {KBG} (weighted centroids)',
                          explained='all training points', n_explained=len(df), nsamples=NS, l1_reg=False,
                          input_space='standardised continuous + 0/1 one-hot (18 columns); one-hot columns and aspect sin/cos summed to factor level',
                          shap_version=shap.__version__)

# ---------------- grouped permutation importance under spatial CV
splits = lc.spatial_splits(df.reset_index(drop=True))
fcols = lc.factor_columns(F)
perm_rows = []; base = {}
pm_models = [sel, 'BLR' if sel == 'GPC' else 'GPC', 'RF', 'RF-cal-sig']
def _perm(m):
    return lc.grouped_permutation_importance(folds, df, m, fcols, splits, NPERM, lc.MASTER_SEED)
outp = Parallel(n_jobs=4)(delayed(_perm)(m) for m in pm_models)
for m, (pi, b0) in zip(pm_models, outp):
    perm_rows.append(pi); base[m] = b0
PI = pd.concat(perm_rows); PI.to_csv(os.path.join(TAB, 'T_grouped_permutation_importance_raw.csv'), index=False)
PS = PI.groupby(['model', 'factor'])[['d_auc', 'd_brier']].agg(['mean', 'std']).reset_index()
PS.columns = ['model', 'factor', 'd_auc_mean', 'd_auc_sd', 'd_brier_mean', 'd_brier_sd']
PS.to_csv(os.path.join(TAB, 'T_grouped_permutation_importance_summary.csv'), index=False)
ps_sel = PS[PS.model == sel].set_index('factor')
imp['perm_d_auc'] = ps_sel.d_auc_mean; imp['perm_d_auc_sd'] = ps_sel.d_auc_sd
imp['perm_d_brier'] = ps_sel.d_brier_mean; imp['perm_d_brier_sd'] = ps_sel.d_brier_sd
imp['rank_perm_auc'] = imp.perm_d_auc.rank(ascending=False); imp['rank_perm_brier'] = imp.perm_d_brier.rank(ascending=False)

# ---------------- SHAP stability over the 5 spatial-fold models
stab = {}
for k, tr, te in splits:
    fmk = folds[(sel, k)]
    sv, ev, _ = kernel_shap(fmk, df.iloc[tr], df.iloc[tr], 'prob', NS_FOLD, lc.MASTER_SEED + k)
    stab[f'fold{k}'] = to_factor(sv).abs().mean()
ST = pd.DataFrame(stab); STr = ST.rank(ascending=False)
imp = imp.join(ST.add_prefix('mean_abs_shap_')).join(STr.add_prefix('rank_'))
imp['rank_fold_min'] = STr.min(1); imp['rank_fold_max'] = STr.max(1); imp['rank_fold_sd'] = STr.std(1)
imp = imp.sort_values('mean_abs_shap_prob', ascending=False)
imp.to_csv(os.path.join(TAB, f'T_importance_{sel}_shap_perm_stability.csv'))
m_, n_ = STr.shape
W = 12 * np.sum((STr.sum(1) - n_ * (m_ + 1) / 2) ** 2) / (n_ ** 2 * (m_ ** 3 - m_))
R['importance'] = imp.reset_index().rename(columns={'index': 'factor'}).to_dict('records')
R['importance_order_shap_prob'] = imp.index.tolist()
R['importance_order_perm_auc'] = imp.sort_values('perm_d_auc', ascending=False).index.tolist()
R['importance_order_perm_brier'] = imp.sort_values('perm_d_brier', ascending=False).index.tolist()
R['rank_agreement'] = dict(
    spearman_shap_vs_perm_auc=float(stats.spearmanr(imp.rank_shap_prob, imp.rank_perm_auc)[0]),
    spearman_shap_vs_perm_brier=float(stats.spearmanr(imp.rank_shap_prob, imp.rank_perm_brier)[0]),
    spearman_shap_prob_vs_latent=float(stats.spearmanr(imp.rank_shap_prob, imp.rank_shap_latent)[0]),
    kendall_W_fold_rankings=float(W),
    mean_spearman_fold_vs_full=float(np.mean([stats.spearmanr(STr.loc[imp.index, c], imp.rank_shap_prob)[0] for c in STr])),
    spearman_fold_vs_full_each={c: float(stats.spearmanr(STr.loc[imp.index, c], imp.rank_shap_prob)[0]) for c in STr})
R['perm_baseline'] = base
R['perm_settings'] = dict(n_repeats=NPERM, unit='factor (all its model columns permuted jointly; aspect sin+cos together; LULC and soil as categories)',
                          where='rows shuffled within each spatial test fold; fold models fixed; pooled OOF AUC and Brier recomputed',
                          seed=lc.MASTER_SEED)
R['precip_rank'] = dict(shap_prob=float(imp.loc['Precipitation', 'rank_shap_prob']), perm_auc=float(imp.loc['Precipitation', 'rank_perm_auc']),
                        perm_brier=float(imp.loc['Precipitation', 'rank_perm_brier']),
                        submitted_paper_top3=['Elevation', 'Precipitation', 'LULC'])
PS_all = PS.copy()
R['permutation_all_models'] = PS_all.to_dict('records')
print(imp.round(4).to_string()); print(R['rank_agreement'])
save_part('07_explain', R)

# figures: see 07b_explain_figures.py (reads the cached outputs above)
import runpy
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), '07b_explain_figures.py'), run_name='__main__')
print('done 07')
