import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import sys, numpy as np, pandas as pd, lsm_core as lc
from scipy.spatial import cKDTree
raw=pd.read_csv(os.path.join(lc.DEFAULT_PATHS['pkg'],'modelling_table_qc119.csv')); lmap=lc.lulc_merge_map(raw); df=lc.prepare_df(raw,lmap).reset_index(drop=True)
F=lc.DEFAULT_FEATURES; v=sys.argv[1]
M5=('BLR','GPC','LR-L2','RF','RF-cal-sig')
if v=='innerbuf':
    orig=lc.inner_splits
    def buf_splits(df_tr,y_tr,seed,grouped=True,n_splits=5):
        sp=orig(df_tr,y_tr,seed,grouped,n_splits)
        if not grouped: return sp
        xy=df_tr[['x_utm','y_utm']].values; out=[]
        for tr,te in sp:
            d,_=cKDTree(xy[te]).query(xy[tr]); out.append((tr[d>=500],te))
        return out
    lc.inner_splits=buf_splits
    feats=F; models=('LR-L2','RF','RF-cal-sig')
else:
    drop={'no_ndvi':['ndvi'],'no_lulc':['lulc_grp'],'no_ndvi_no_lulc':['ndvi','lulc_grp']}[v]
    feats=[f for f in F if f not in drop]; models=M5
cv=lc.run_spatial_cv(df,feats,models=models,youden=False,n_jobs=2)
cv['oof'].to_csv(f'oof_{v}.csv',index=False); cv['info'].to_csv(f'info_{v}.csv',index=False)
print(v, cv['metrics'][['roc_auc','brier','ece']].round(3))
