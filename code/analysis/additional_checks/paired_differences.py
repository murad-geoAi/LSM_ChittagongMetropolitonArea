import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import numpy as np, pandas as pd, lsm_core as lc
from scipy import stats
o0=pd.read_csv('oof_primary.csv'); y=o0.label.values.astype(int)
ib=pd.read_csv('oof_innerbuf.csv')
for m in ['LR-L2','RF','RF-cal-sig']: print('innerbuf maxdiff',m,np.abs(ib['p_'+m]-o0['p_'+m]).max())
idx=lc.bootstrap_indices(y,2000,lc.MASTER_SEED); fns=lc.metric_fn_table()
for v in ['no_ndvi','no_lulc','no_ndvi_no_lulc']:
    o=pd.read_csv(f'oof_{v}.csv'); assert (o.point_id==o0.point_id).all()
    for m in ['GPC','RF','RF-cal-sig','BLR','LR-L2']:
        s=[]
        for k in ['roc_auc','brier']:
            f=fns[k]; a,b=o0['p_'+m].values,o['p_'+m].values
            d0=f(y,b)-f(y,a); ds=np.array([f(y[i],b[i])-f(y[i],a[i]) for i in idx]); lo,hi=lc.ci(ds)
            s.append(f'{k} {f(y,b):.3f} d={d0:+.3f} ({lo:+.3f},{hi:+.3f})')
        print(v,m,' | '.join(s))
# uncertainty on OOF (GPC)
mu,var=o0.mu_GPC.values,o0.var_GPC.values
d=lc.decompose_uncertainty(mu,var); print(d.keys() if isinstance(d,dict) else type(d))
