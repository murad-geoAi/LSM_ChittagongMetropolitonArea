import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import sys, numpy as np, pandas as pd, lsm_core as lc
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
raw=pd.read_csv(os.path.join(lc.DEFAULT_PATHS['pkg'],'modelling_table_qc119.csv')); lmap=lc.lulc_merge_map(raw); df=lc.prepare_df(raw,lmap).reset_index(drop=True)
mode=sys.argv[1]
if mode=='grouped':
    orig=lc.inner_oof
    def inner_oof(fm, df_tr, df_levels, seed, grouped_inner=True):
        if fm.name not in ('RF-cal-sig','RF-cal-iso'): return orig(fm,df_tr,df_levels,seed,grouped_inner)
        y=df_tr['label'].values.astype(int); sp=lc.inner_splits(df_tr,y,seed+1,grouped_inner); oof=np.full(len(y),np.nan)
        for tr,te in sp:
            sub=df_tr.iloc[tr]; cal_sp=lc.inner_splits(sub,y[tr],seed,True,n_splits=3)
            m=CalibratedClassifierCV(clone(fm.est.estimator),method=fm.info['calibration'],cv=cal_sp,ensemble=True).fit(sub[fm.features],y[tr])
            oof[te]=m.predict_proba(df_tr.iloc[te][fm.features])[:,1]
        return oof
    lc.inner_oof=inner_oof
cv=lc.run_spatial_cv(df,lc.DEFAULT_FEATURES,models=('RF-cal-sig',),youden=True,n_jobs=1)
o=cv['oof']; y=o.label.values; p=o['p_RF-cal-sig'].values; t=o['youden_thr_RF-cal-sig'].values
pred=p>=t; fnr=np.mean(~pred[y==1]); fpr=np.mean(pred[y==0])
print(mode,'thr by fold',o.groupby('spatial_fold')['youden_thr_RF-cal-sig'].first().round(3).tolist(),'FNR %.3f FPR %.3f'%(fnr,fpr))
