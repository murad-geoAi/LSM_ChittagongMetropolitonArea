"""11 Baseline for the sensitivity analyses: rerun the primary 5-model spatial CV (youden off) through the
same lsm_core path used by every sensitivity run, check it reproduces the cached core OOF
(cache/oof_spatial_qc119.csv), and refit the full-data primary GPC map (checked against
cache/grid_predictions.parquet). Outputs go to cache/sensitivity/ only."""
import os, time, importlib
import numpy as np, pandas as pd
import lsm_core as lc
su = importlib.import_module('10_sens_util')

t0 = time.time()
raw = su.primary_raw()
df, lmap = su.prep(raw)
sp, comp, dmin = su.check_splits(df)
print(comp.to_string(), dmin)
oof, met, _ = su.cv_run(df, tag='primary')
core = pd.read_csv(os.path.join(su.CACHE, 'oof_spatial_qc119.csv'))
repro = {}
for m in su.MODELS5:
    repro[m] = float(np.max(np.abs(oof['p_' + m].values - core['p_' + m].values)))
print('max |p - core p|', repro)
print(met[su.METRICS].round(3))

fn = os.path.join(su.SCACHE, 'map_primary_GPC.npz')
if not os.path.exists(fn):
    grid = su.load_grid(lmap)
    mp = lc.fit_final_and_map(df, su.F, grid, models=('GPC',))['GPC']
    a = mp['arrays']
    np.savez_compressed(fn, p_mean=a['p_mean'], epi_sd=a['epi_sd'], latent_sd=a['latent_sd'],
                        kernel=str(mp['model'].info['kernel']))
z = np.load(fn)
gp = pd.read_parquet(os.path.join(su.CACHE, 'grid_predictions.parquet'))
map_repro = dict(max_abs_p=float(np.max(np.abs(z['p_mean'] - gp['GPC_p_mean'].values))),
                 max_abs_episd=float(np.max(np.abs(z['epi_sd'] - gp['GPC_epi_sd'].values))))
print('map reproduction', map_repro, str(z['kernel']))
su.save_part('11_baseline', dict(oof_reproduction_max_abs_diff=repro, map_reproduction=map_repro,
                                 metrics=met[su.METRICS].to_dict('index'), lulc_map=lmap,
                                 min_train_test_distance_m=dmin, runtime_s=time.time() - t0))
print('t', time.time() - t0)
