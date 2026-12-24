import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import time, numpy as np, pandas as pd, lsm_core as lc
raw=pd.read_csv(os.path.join(lc.DEFAULT_PATHS['pkg'],'modelling_table_qc119.csv'))
lmap=lc.lulc_merge_map(raw); df=lc.prepare_df(raw,lmap).reset_index(drop=True)
F=lc.DEFAULT_FEATURES
t=time.time()
cv=lc.run_spatial_cv(df,F,models=('BLR','GPC','LR-L2','RF','RF-cal-sig'),youden=False,n_jobs=2)
cv['oof'].to_csv('oof_primary.csv',index=False); print(cv['metrics'][['roc_auc','brier','ece']].round(3)); print(time.time()-t)
