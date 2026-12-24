"""16 (E) Road layer: distance-to-road replaced by alt_dist_road_published_m (120-line Road.shp), same log1p
transform, 5-model spatial CV, deltas vs primary with paired bootstrap CI.
(F) Negative eligibility: distribution of non-landslide min_dist_to_landslide_m (distance to the nearest of
the 162 original landslide rows; package buffer 200 m) in the primary table, plus distance to the nearest of
the 119 documented landslides from coordinates; primary spatial CV for GPC and RF after dropping
non-landslides closer than 500 m to any landslide (by min_dist_to_landslide_m)."""
import os, time, importlib
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import lsm_core as lc
su = importlib.import_module('10_sens_util')

t0 = time.time()
raw = su.primary_raw(); df, lmap = su.prep(raw)
oof0 = pd.read_csv(os.path.join(su.SCACHE, 'oof_primary.csv')); met0 = su.metrics_from_oof(oof0)
y = oof0.label.values

# ---------------------------------------------------------------- E
assert raw.alt_dist_road_published_m.notna().all()
dfe = df.copy(); dfe['dist_road_log1p'] = np.log1p(raw.alt_dist_road_published_m.astype(float).values)
from scipy.stats import spearmanr, skew
road_desc = dict(spearman_osm_vs_published_points=float(spearmanr(raw.dist_road_m, raw.alt_dist_road_published_m)[0]),
                 skew_published_points=float(skew(raw.alt_dist_road_published_m)),
                 median_published_L=float(raw.loc[raw.label == 1, 'alt_dist_road_published_m'].median()),
                 median_published_NL=float(raw.loc[raw.label == 0, 'alt_dist_road_published_m'].median()),
                 median_osm_L=float(raw.loc[raw.label == 1, 'dist_road_m'].median()),
                 median_osm_NL=float(raw.loc[raw.label == 0, 'dist_road_m'].median()))
print(road_desc)
oofe, mete, _ = su.cv_run(dfe, tag='E_published_road')
rows = []
for m in su.MODELS5:
    bd = su.paired_boot_delta(y, oof0['p_' + m].values, oofe['p_' + m].values, metrics=su.METRICS)
    for k in su.METRICS:
        rows.append(dict(model=m, metric=k, primary=met0.loc[m, k], published_road=mete.loc[m, k],
                         delta=bd[k]['delta'], ci_lo=bd[k]['lo'], ci_hi=bd[k]['hi'],
                         ci_excludes_0=bool(bd[k]['lo'] > 0 or bd[k]['hi'] < 0)))
E = pd.DataFrame(rows); E.to_csv(os.path.join(su.TAB, 'S_E_road_layer_deltas_bootCI.csv'), index=False)
print(E[E.metric.isin(['roc_auc', 'brier'])].round(4).to_string(), flush=True)

# ---------------------------------------------------------------- F
nl = raw[raw.label == 0]
xyL = raw.loc[raw.label == 1, ['x_utm', 'y_utm']].values
d119, _ = cKDTree(xyL).query(nl[['x_utm', 'y_utm']].values)
qs = [0, .05, .10, .25, .5, .75, .9, .95, 1]
drow = []
for name, v in [('min_dist_to_landslide_m (162 original rows)', nl.min_dist_to_landslide_m.values),
                ('distance to nearest of 119 documented (computed)', d119)]:
    r = dict(distance=name, n=len(v), mean=float(np.mean(v)))
    r.update({f'q{int(q * 100):02d}': float(np.quantile(v, q)) for q in qs})
    for t in (200, 300, 500, 1000):
        r[f'n_lt_{t}m'] = int(np.sum(v < t))
    drow.append(r)
FD = pd.DataFrame(drow); FD.to_csv(os.path.join(su.TAB, 'S_F_nonlandslide_distance_distribution.csv'), index=False)
print(FD.T.to_string())
keep = (raw.label == 1) | (raw.min_dist_to_landslide_m >= 500)
rawf = raw[keep].reset_index(drop=True)
dff, lmapf = su.prep(rawf)
sp, comp, dmin = su.check_splits(dff); assert dmin >= 500
comp.to_csv(os.path.join(su.TAB, 'S_F_fold_composition_nl_ge500m.csv'), index=False)
print(comp.to_string(), lmapf)
ooff, metf, _ = su.cv_run(dff, models=('GPC', 'RF'), tag='F_nl_ge500m')
rws = oof0.point_id.isin(rawf.point_id).values
met0r = su.metrics_from_oof(oof0, rows=rws)
ref = oof0[rws].set_index('point_id').loc[ooff.point_id]
frows = []
for m in ('GPC', 'RF'):
    bd = su.paired_boot_delta(ooff.label.values, ref['p_' + m].values, ooff['p_' + m].values, metrics=su.METRICS)
    for k in su.METRICS:
        frows.append(dict(model=m, metric=k, n_landslides=int(dff.label.sum()), n_nonlandslides=int((dff.label == 0).sum()),
                          primary_all_rows=met0.loc[m, k], primary_scored_on_kept_rows=met0r.loc[m, k],
                          refit_without_close_nl=metf.loc[m, k],
                          delta_refit_vs_primary_same_rows=bd[k]['delta'], ci_lo=bd[k]['lo'], ci_hi=bd[k]['hi'],
                          delta_refit_vs_primary_all_rows=metf.loc[m, k] - met0.loc[m, k]))
FF = pd.DataFrame(frows); FF.to_csv(os.path.join(su.TAB, 'S_F_buffer500_metrics.csv'), index=False)
print(FF.round(4).to_string())
su.save_part('16_EF', dict(road_desc=road_desc, lulc_map_F=lmapf, n_dropped_nl=int((~keep).sum()), runtime_s=time.time() - t0))
print('done', time.time() - t0)
