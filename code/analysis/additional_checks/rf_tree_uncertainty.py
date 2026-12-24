import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import numpy as np, pandas as pd, lsm_core as lc
from scipy import stats
raw=pd.read_csv(os.path.join(lc.DEFAULT_PATHS['pkg'],'modelling_table_qc119.csv')); lmap=lc.lulc_merge_map(raw); df=lc.prepare_df(raw,lmap).reset_index(drop=True)
cv=lc.run_spatial_cv(df,lc.DEFAULT_FEATURES,models=('RF',),youden=False,keep_models=True,n_jobs=1)
oof=cv['oof']; y=oof.label.values
P=np.zeros(len(df)); EV=np.zeros(len(df)); AL=np.zeros(len(df)); MI=np.zeros(len(df)); LEAF01=[]
def H(p):
    p=np.clip(p,1e-12,1-1e-12); return -(p*np.log(p)+(1-p)*np.log(1-p))
for (m,k),fm in cv['models'].items():
    te=[t for (kk,tr,t) in cv['splits'] if kk==k][0]
    pre=fm.est.named_steps['prep']; rf=fm.est.named_steps['clf']
    Z=pre.transform(df.iloc[te][fm.features])
    T=np.array([t.predict_proba(Z)[:,1] for t in rf.estimators_])  # trees x points
    LEAF01.append(np.mean((T==0)|(T==1)))
    pm=T.mean(0); P[te]=pm; EV[te]=T.var(0); AL[te]=(T*(1-T)).mean(0); MI[te]=H(pm)-H(T).mean(0)
print('share of tree outputs exactly 0/1',np.round(LEAF01,3))
tot=P*(1-P); se=(y-P)**2
print('max |tot-(EV+AL)|',np.abs(tot-EV-AL).max(),'median epi share',np.median(EV/np.maximum(tot,1e-12)))
def prho(a,b,c):
    ra,rb,rc=[stats.rankdata(v) for v in (a,b,c)]; X=np.c_[np.ones_like(rc),rc]
    ea=ra-X@np.linalg.lstsq(X,ra,rcond=None)[0]; eb=rb-X@np.linalg.lstsq(X,rb,rcond=None)[0]; return stats.pearsonr(ea,eb)
for nm,u in [('epi_sd',np.sqrt(EV)),('share',EV/np.maximum(tot,1e-12)),('MI',MI)]:
    r=stats.spearmanr(u,se); pr=prho(u,se,tot); rt=stats.spearmanr(u,tot)
    print(nm,f'rho_tot {rt[0]:.3f} raw {r[0]:.3f} partial {pr[0]:.3f} p={pr[1]:.3g}')
# terciles of epi sd
q=pd.qcut(np.sqrt(EV),3,labels=False)
for t in range(3): print('tercile',t,'brier',round(np.mean(se[q==t]),3),'err',round(np.mean(((P>=.5)!=y)[q==t]),3))
print('AUC check', lc.binary_metrics(y,P)['roc_auc'], 'vs oof', lc.binary_metrics(y,oof.p_RF.values)['roc_auc'])
