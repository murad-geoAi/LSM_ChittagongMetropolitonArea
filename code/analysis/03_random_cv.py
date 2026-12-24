"""03 Repeated stratified random CV (5-fold x 10 repeats), primary dataset; used only to quantify the
optimism of non-spatial validation and for the Friedman/Nemenyi analysis."""
import os, time
import pandas as pd
import lsm_core as lc
from common import *

t0 = time.time()
df, lmap = load_primary('qc119')
r = lc.run_random_cv(df, features(), models=lc.MODEL_ORDER, n_splits=5, n_repeats=10, n_jobs=8, verbose=2,
                    cache_dir=os.path.join(CACHE, 'random_cv_jobs_qc119'))
r['fold_metrics'].to_csv(os.path.join(TAB, 'T_random_cv_fold_metrics.csv'), index=False)
r['pooled_metrics'].to_csv(os.path.join(TAB, 'T_random_cv_pooled_per_repeat.csv'), index=False)
r['oof'].to_csv(os.path.join(CACHE, 'oof_random_qc119.csv'), index=False)
print(r['pooled_metrics'].groupby('model')[['roc_auc', 'brier', 'mcc', 'ece']].mean().round(3))
print('t', time.time() - t0)
