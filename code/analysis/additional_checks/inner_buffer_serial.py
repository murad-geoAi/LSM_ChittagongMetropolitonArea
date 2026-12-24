import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import numpy as np, pandas as pd, lsm_core as lc
from scipy.spatial import cKDTree
raw=pd.read_csv(os.path.join(lc.DEFAULT_PATHS['pkg'],'modelling_table_qc119.csv')); lmap=lc.lulc_merge_map(raw); df=lc.prepare_df(raw,lmap).reset_index(drop=True)
orig=lc.inner_splits
NDROP=[]
def buf_splits(df_tr,y_tr,seed,grouped=True,n_splits=5):
    sp=orig(df_tr,y_tr,seed,grouped,n_splits)
    if not grouped: return sp
    xy=df_tr[['x_utm','y_utm']].values; out=[]
    for tr,te in sp:
        d,_=cKDTree(xy[te]).query(xy[tr]); keep=tr[d>=500]; NDROP.append(len(tr)-len(keep)); out.append((keep,te))
    return out
lc.inner_splits=buf_splits
cv=lc.run_spatial_cv(df,lc.DEFAULT_FEATURES,models=('LR-L2','RF','RF-cal-sig'),youden=False,n_jobs=1)
cv['oof'].to_csv('oof_innerbuf2.csv',index=False); cv['info'].to_csv('info_innerbuf2.csv',index=False)
print(cv['metrics'][['roc_auc','brier','ece','mcc']].round(4)); print('dropped per inner split', np.percentile(NDROP,[0,50,100]), len(NDROP))
