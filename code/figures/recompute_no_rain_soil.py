"""GPC refitted without precipitation and soil texture (Fig. S11), checked against S_B_GPC_map_agreement.csv."""
import sys, os, warnings; warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'analysis'))
import numpy as np, pandas as pd, lsm_core as lc
P = lc.DEFAULT_PATHS; DATA = P['pkg']; TAB = os.path.join(P['out'], 'tables'); T = os.path.join(P['dataset'], 'tables')
os.makedirs(os.path.join(H, 'data'), exist_ok=True)
raw = pd.read_csv(os.path.join(DATA, 'modelling_table_qc119.csv')); lm = lc.lulc_merge_map(raw); df = lc.prepare_df(raw, lm).reset_index(drop=True)
g = lc.prepare_df(pd.read_csv(os.path.join(T, 'prediction_grid.csv')), lm); F = [f for f in lc.DEFAULT_FEATURES if f not in ('precip_mm', 'soil_code')]; print(F)
a = lc.fit_final_and_map(df, F, g, models=('GPC',))['GPC']['arrays']; p = pd.read_csv(os.path.join(TAB, 'grid_predictions_94022cells.csv'))
dp, ds = a['p_mean']-p.GPC_p_mean.values, a['epi_sd']-p.GPC_epi_sd.values
from scipy import stats; br = [.2, .4, .6, .8]
print('rho', stats.spearmanr(a['p_mean'], p.GPC_p_mean)[0], 'mad', abs(dp).mean(), 'mean diff', dp.mean(), 'changed %', np.mean(lc.classify(a['p_mean'], br) != lc.classify(p.GPC_p_mean.values, br))*100, 'mad sd', abs(ds).mean(), ds.mean())
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'gpc_no_rain_soil_diff.npz'), dp=dp, ds=ds); print(np.percentile(dp, [0, 1, 50, 99, 100]), np.percentile(ds, [0, 1, 50, 99, 100]))
