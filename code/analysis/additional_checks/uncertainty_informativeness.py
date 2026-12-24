import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import numpy as np, pandas as pd, lsm_core as lc
from scipy import stats
o=pd.read_csv('oof_primary.csv'); y=o.label.values
def prho(a,b,c):
    ra,rb,rc=[stats.rankdata(v) for v in (a,b,c)]
    X=np.c_[np.ones_like(rc),rc]
    ea=ra-X@np.linalg.lstsq(X,ra,rcond=None)[0]; eb=rb-X@np.linalg.lstsq(X,rb,rcond=None)[0]
    return stats.pearsonr(ea,eb)
for M in ['GPC','BLR']:
    d=lc.decompose_uncertainty(o['mu_'+M].values,o['var_'+M].values)
    share=d['epi_var']/d['total']
    for pname,p in [('pGH',d['p_mean']),('pmodel',o['p_'+M].values)]:
        se=(p-y)**2
        for nm,u in [('episd',d['epi_sd']),('share',share),('MI',d['MI']),('latsd',d['latent_sd']),('relMI',d['MI']/d['H_total'])]:
            r=stats.spearmanr(u,se); pr=prho(u,se,d['total'])
            print(M,pname,nm,f'raw {r[0]:.3f} p={r[1]:.3g} partial {pr[0]:.3f} p={pr[1]:.3g}')
    print(M,'median share OOF',np.median(share))
g=pd.read_csv(os.path.join(lc.DEFAULT_PATHS['out'],'tables','grid_predictions_94022cells.csv'))
for M in ['GPC','BLR']:
    tot=g[M+'_p_mean']*(1-g[M+'_p_mean']); share=g[M+'_epi_sd']**2/tot
    print(M,'grid share median',share.median(), 'q05,q95',share.quantile([.05,.95]).values)
    for nm,u in [('episd',g[M+'_epi_sd']),('share',share),('MI',g[M+'_MI'])]:
        print(M,nm,'rho w total',round(stats.spearmanr(u,tot)[0],3),'w latsd',round(stats.spearmanr(u,g[M+'_latent_sd'])[0],3),'w p',round(stats.spearmanr(u,g[M+'_p_mean'])[0],3))
