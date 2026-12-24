"""02 Spatial block CV (primary 119-landslide dataset) + all-151 sensitivity run + scoring of the 32
QC-excluded landslides by the 119-trained fold models."""
import os, time, joblib
import numpy as np, pandas as pd
import lsm_core as lc
from common import *

t0 = time.time()
F = features()
df, lmap = load_primary('qc119')
splits = lc.spatial_splits(df)
comp = lc.fold_composition(df, splits)
dist = lc.min_train_test_distance(df, splits)
comp['min_train_test_distance_m'] = comp.fold.map(dist)
comp.to_csv(os.path.join(TAB, 'T_fold_composition.csv'), index=False)
print(comp.to_string()); assert min(dist.values()) >= 500

models = lc.MODEL_ORDER + ['GPC-ARD']
cv = lc.run_spatial_cv(df, F, models=models, youden=True, keep_models=True, n_jobs=8, verbose=5)
cv['oof'].to_csv(os.path.join(CACHE, 'oof_spatial_qc119.csv'), index=False)
cv['fold_metrics'].to_csv(os.path.join(TAB, 'T_spatial_cv_fold_metrics.csv'), index=False)
cv['info'].to_csv(os.path.join(TAB, 'T_spatial_cv_fold_hyperparameters.csv'), index=False)
joblib.dump(cv['models'], os.path.join(CACHE, 'fold_models_qc119.joblib'))
for m in models:
    p = cv['oof']['p_' + m]
    assert p.notna().all() and p.between(0, 1).all(), m
print(cv['metrics'][['roc_auc', 'brier', 'mcc', 'ece']].round(3)); print('t', time.time() - t0)

# --- 32 excluded landslides scored by the 119-trained fold models (each by the model of its fold)
a151, _ = load_primary('all151')
exc = a151[(a151.label == 1) & (a151.qc_class != 'documented')].reset_index(drop=True)
rows = []
for m in lc.MODEL_ORDER:
    p = np.array([cv['models'][(m, int(f))].predict(exc.iloc[[i]])[0] for i, f in enumerate(exc.spatial_fold)])
    exc['p_' + m] = p
exc.to_csv(os.path.join(CACHE, 'excluded32_scored_by_fold_models.csv'), index=False)

# --- sensitivity: all 151 landslides (same 151 non-landslides)
cv151 = lc.run_spatial_cv(a151, F, models=lc.MODEL_ORDER, youden=False, keep_models=False, n_jobs=8, verbose=5)
cv151['oof'].to_csv(os.path.join(CACHE, 'oof_spatial_all151.csv'), index=False)
cv151['fold_metrics'].to_csv(os.path.join(TAB, 'T_spatial_cv_fold_metrics_all151.csv'), index=False)
cv151['info'].to_csv(os.path.join(TAB, 'T_spatial_cv_fold_hyperparameters_all151.csv'), index=False)
comp151 = lc.fold_composition(a151.reset_index(drop=True), lc.spatial_splits(a151.reset_index(drop=True)))
comp151.to_csv(os.path.join(TAB, 'T_fold_composition_all151.csv'), index=False)
print(cv151['metrics'][['roc_auc', 'brier', 'mcc', 'ece']].round(3)); print('t', time.time() - t0)
save_part('02_spatial_cv_run', dict(fold_composition=comp.to_dict('records'), min_train_test_distance_m=dist,
                                    fold_composition_all151=comp151.to_dict('records'), runtime_s=time.time() - t0))
