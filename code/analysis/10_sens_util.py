"""10_sens_util.py -- shared helpers for the sensitivity analyses (scripts 11-16).

Imported by the other sensitivity scripts via importlib (module name starts with a digit):
    su = importlib.import_module('10_sens_util')
Reuses lsm_core exactly: prepare_df / lulc_merge_map (rule re-applied to each modelling table, label-free),
the primary feature list from cache/predictor_config.json, run_spatial_cv (buffered spatial 5-fold CV,
500 m exclusion column), pooled OOF metrics at 0.5, seed 20261108. Nothing here tunes on test folds.
"""
import os, json
import numpy as np
import pandas as pd
from scipy import stats
import lsm_core as lc
from common import (ROOT, TAB, FIG, CACHE, DATA, PRIMARY_CSV, ALL151_CSV, GRID_CSV, NpEnc, _clean,
                    features as _features)

SEED = lc.MASTER_SEED
MODELS5 = ('BLR', 'GPC', 'LR-L2', 'RF', 'RF-cal-sig')
METRICS = ['roc_auc', 'pr_auc', 'brier', 'log_loss', 'ece', 'mcc', 'fnr', 'fpr']
LOWER_BETTER = {'brier', 'log_loss', 'ece', 'fnr', 'fpr'}
FIXED_BREAKS = [0.2, 0.4, 0.6, 0.8]
EPI_SD_BREAKS_C2 = [0.18134216862843452, 0.26868601697378913]  # primary bivariate scheme C2 (Jenks on GPC epistemic SD), results.json 06
PKG_TABLES = os.path.join(lc.DEFAULT_PATHS['dataset'], 'tables')
REPL_CSV = os.path.join(PKG_TABLES, 'nonlandslide_replicates.csv')
SCACHE = os.path.join(CACHE, 'sensitivity'); os.makedirs(SCACHE, exist_ok=True)
SPARTS = os.path.join(SCACHE, 'parts'); os.makedirs(SPARTS, exist_ok=True)
F = _features()   # 14 features -> 18 model columns (TRI removed)


def prep(raw):
    """Same preprocessing as the core run: LULC merge rule applied to this table, then prepare_df."""
    lmap = lc.lulc_merge_map(raw)
    return lc.prepare_df(raw, lmap).reset_index(drop=True), lmap


def primary_raw():
    return pd.read_csv(PRIMARY_CSV)


def check_splits(df):
    sp = lc.spatial_splits(df)
    d = lc.min_train_test_distance(df, sp)
    comp = lc.fold_composition(df, sp)
    comp['min_train_test_distance_m'] = comp.fold.map(d)
    return sp, comp, min(d.values())


def cv_run(df, feats=None, models=MODELS5, keep_models=False, tag=None, n_jobs=8):
    """Spatial CV with on-disk cache of the OOF table (resumable). Returns (oof, metrics, info)."""
    feats = feats or F
    fn = os.path.join(SCACHE, f'oof_{tag}.csv') if tag else None
    if fn and os.path.exists(fn) and not keep_models:
        oof = pd.read_csv(fn)
        met = metrics_from_oof(oof, models)
        return oof, met, None
    cv = lc.run_spatial_cv(df, feats, models=models, youden=False, keep_models=keep_models, n_jobs=n_jobs)
    if fn:
        cv['oof'].to_csv(fn, index=False)
        cv['info'].to_csv(os.path.join(SCACHE, f'info_{tag}.csv'), index=False)
    return cv['oof'], cv['metrics'], cv


def metrics_from_oof(oof, models=MODELS5, rows=None):
    o = oof if rows is None else oof.loc[rows]
    y = o['label'].values.astype(int)
    return pd.DataFrame({m: lc.binary_metrics(y, o['p_' + m].values) for m in models}).T


def paired_boot_delta(y, p_ref, p_new, n_boot=2000, seed=SEED, metrics=('roc_auc', 'brier')):
    """Paired stratified bootstrap (same resampled rows for both predictions) of new - ref."""
    y = np.asarray(y).astype(int)
    idx = lc.bootstrap_indices(y, n_boot, seed)
    fns = lc.metric_fn_table()
    out = {}
    for m in metrics:
        if m in fns:
            f = fns[m]
        else:
            f = lambda yy, pp, m=m: lc.threshold_metrics(yy, pp)[m]
        d0 = f(y, p_new) - f(y, p_ref)
        ds = np.array([f(y[i], p_new[i]) - f(y[i], p_ref[i]) for i in idx])
        lo, hi = lc.ci(ds)
        out[m] = dict(delta=float(d0), lo=lo, hi=hi)
    return out


def selection_rule(met):
    """Pre-specified rule: eligible = BLR, GPC; lexicographic on Brier, log loss, AUC, MCC, ECE."""
    crit = [('brier', False), ('log_loss', False), ('roc_auc', True), ('mcc', True), ('ece', False)]
    a, b = met.loc['GPC'], met.loc['BLR']
    for c, hib in crit:
        if a[c] != b[c]:
            gpc_wins = (a[c] > b[c]) if hib else (a[c] < b[c])
            return ('GPC' if gpc_wins else 'BLR'), c
    return 'tie', None


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def load_grid(lmap):
    return lc.prepare_df(pd.read_csv(GRID_CSV), lmap)


def map_compare(a, b, sda=None, sdb=None):
    """Agreement between two GPC grid predictions (probability + optional epistemic SD)."""
    ca = lc.classify(a, FIXED_BREAKS); cb = lc.classify(b, FIXED_BREAKS)
    r = dict(spearman_p=float(stats.spearmanr(a, b)[0]), mad_p=float(np.mean(np.abs(a - b))),
             mean_diff_p=float(np.mean(b - a)), max_abs_diff_p=float(np.max(np.abs(a - b))),
             pct_cells_change_fixed_class=float(np.mean(ca != cb) * 100),
             kappa_fixed_class=lc.cohen_kappa(ca, cb))
    from sklearn.metrics import cohen_kappa_score
    r['kappa_linear_fixed_class'] = float(cohen_kappa_score(ca, cb, weights='linear'))
    if sda is not None:
        ea = lc.classify(sda, EPI_SD_BREAKS_C2); eb = lc.classify(sdb, EPI_SD_BREAKS_C2)
        r.update(spearman_episd=float(stats.spearmanr(sda, sdb)[0]), mad_episd=float(np.mean(np.abs(sda - sdb))),
                 mean_diff_episd=float(np.mean(sdb - sda)),
                 pct_cells_change_episd_class_C2=float(np.mean(ea != eb) * 100),
                 kappa_episd_class_C2=lc.cohen_kappa(ea, eb))
    return r


def save_part(name, obj):
    json.dump(_clean(obj), open(os.path.join(SPARTS, f'{name}.json'), 'w'), indent=1, cls=NpEnc)


def fmt(x, d=3):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'
