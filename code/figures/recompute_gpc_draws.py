import sys, os, warnings; warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'analysis'))
import numpy as np, pandas as pd, json
import lsm_core as lc
from joblib import Parallel, delayed
OUT = os.path.join(H, 'data', 'gpc_draws_mean_sd.npz')
P = lc.DEFAULT_PATHS; DATA = P['pkg']; TAB = os.path.join(P['out'], 'tables'); T = os.path.join(P['dataset'], 'tables')
os.makedirs(os.path.join(H, 'data'), exist_ok=True)
prim = pd.read_csv(os.path.join(DATA, 'modelling_table_qc119.csv')); L = prim[prim.label == 1]
R = pd.read_csv(os.path.join(T, 'nonlandslide_replicates.csv')); cols = list(R.columns)
F = lc.DEFAULT_FEATURES
def one(s, r):
    raw = pd.concat([L[cols], R[(R.strategy == s) & (R.replicate == r)][cols]], ignore_index=True)
    lm = lc.lulc_merge_map(raw); df = lc.prepare_df(raw, lm).reset_index(drop=True)
    g = lc.prepare_df(pd.read_csv(os.path.join(T, 'prediction_grid.csv')), lm)
    m = lc.fit_final_and_map(df, F, g, models=('GPC',))['GPC']
    return s, r, m['arrays']['p_mean'], m['model'].info['log_marginal_likelihood']
if __name__ == '__main__':
    print('features', len(F), F)
    D = [(s, r) for s in ('random', 'terrain_matched') for r in range(1, 11)]
    res = Parallel(n_jobs=4)(delayed(one)(*d) for d in D)
    ref = pd.read_csv(os.path.join(TAB, 'S_A_GPC_map_per_draw.csv')).set_index(['strategy', 'replicate'])
    for s, r, p, l in res:
        q = ref.loc[(s, r)]
        print(s, r, 'dLML %.2e' % (l-q.log_marginal_likelihood), 'dmean %.2e' % (p.mean()-q.grid_p_mean), 'dmed %.2e' % (np.median(p)-q.grid_p_median))
    out = {}
    for s in ('random', 'terrain_matched'):
        X = np.vstack([p for a, r, p, l in res if a == s]); out[s+'_mean'] = X.mean(0); out[s+'_sd'] = X.std(0, ddof=1)
    np.savez_compressed(OUT, **out); print('saved')
