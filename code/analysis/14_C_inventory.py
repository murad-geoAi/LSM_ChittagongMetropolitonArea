"""14 (C) Inventory sensitivity. Side-by-side pooled spatial-OOF metrics for
  119 documented (primary; script 11 rerun, identical to core),
  151 = all (core run, cache/oof_spatial_all151.csv, not refitted),
  119 + 16 NASA COOLR (qc_class excluded_coolr_accuracy_ge_1km),
  119 + 16 unattributed rounded-coordinate (qc_class excluded_no_attributes_rounded_coords),
all with the same 151 random non-landslides, same folds/exclusion columns (from the 151 table; the
landslide exclusion strings are identical to the qc119 table). Each run is scored (a) on all its rows and
(b) on the common 119 documented + 151 non-landslide rows, where a paired bootstrap vs primary is valid."""
import os, time, importlib
import numpy as np, pandas as pd
import lsm_core as lc
su = importlib.import_module('10_sens_util')

t0 = time.time()
a151 = pd.read_csv(su.ALL151_CSV)
oof0 = pd.read_csv(os.path.join(su.SCACHE, 'oof_primary.csv'))
runs = {'119_documented': oof0}
core151 = pd.read_csv(os.path.join(su.CACHE, 'oof_spatial_all151.csv'))
runs['151_all'] = core151
for name, grp in [('119_plus_16_COOLR', 'excluded_coolr_accuracy_ge_1km'),
                  ('119_plus_16_unattributed', 'excluded_no_attributes_rounded_coords')]:
    raw = a151[(a151.label == 0) | (a151.qc_class == 'documented') | (a151.qc_class == grp)].reset_index(drop=True)
    assert int(raw.label.sum()) == 135 and int((raw.label == 0).sum()) == 151
    df, lmap = su.prep(raw)
    sp, comp, dmin = su.check_splits(df); assert dmin >= 500, dmin
    oof, met, _ = su.cv_run(df, tag=f'C_{name}')
    runs[name] = oof
    print(name, dmin, lmap, met[['roc_auc', 'brier']].round(3).to_dict(), round(time.time() - t0), flush=True)

qc = a151.set_index('point_id').qc_class
doc_ids = set(oof0.point_id)
rows, drows = [], []
ref = oof0.set_index('point_id')
for name, oof in runs.items():
    nL = int(oof.label.sum())
    for scope in ('all_rows', 'documented119_plus_151NL'):
        rws = None if scope == 'all_rows' else oof.point_id.isin(doc_ids).values
        met = su.metrics_from_oof(oof, rows=rws)
        for m in su.MODELS5:
            rows.append(dict(inventory=name, n_landslides=nL, eval_scope=scope,
                             n_eval=int(len(oof) if rws is None else rws.sum()), model=m,
                             **met.loc[m, su.METRICS].to_dict()))
    if name != '119_documented':
        o = oof[oof.point_id.isin(doc_ids)].set_index('point_id').loc[ref.index]
        for m in su.MODELS5:
            bd = su.paired_boot_delta(ref.label.values, ref['p_' + m].values, o['p_' + m].values)
            for k in ('roc_auc', 'brier'):
                drows.append(dict(inventory=name, model=m, metric=k, eval_scope='documented119_plus_151NL',
                                  delta_vs_primary=bd[k]['delta'], ci_lo=bd[k]['lo'], ci_hi=bd[k]['hi']))
        # how the added landslides are scored OOF by the run that trained on them
        add = oof[(oof.label == 1) & (~oof.point_id.isin(doc_ids))]
        for g, sub in add.groupby(add.point_id.map(qc)):
            for m in su.MODELS5:
                drows.append(dict(inventory=name, model=m, metric='added_landslides_mean_oof_p', eval_scope=g,
                                  n=len(sub), delta_vs_primary=float(sub['p_' + m].mean()),
                                  share_ge_0_5=float((sub['p_' + m] >= .5).mean())))
T = pd.DataFrame(rows); T.to_csv(os.path.join(su.TAB, 'S_C_inventory_metrics.csv'), index=False)
pd.DataFrame(drows).to_csv(os.path.join(su.TAB, 'S_C_inventory_deltas_bootCI.csv'), index=False)
print(T[T.model.isin(['GPC', 'RF'])].pivot_table(index=['inventory', 'eval_scope'], columns='model',
                                                 values=['roc_auc', 'brier']).round(3).to_string())
su.save_part('14_C', dict(runtime_s=time.time() - t0))
