"""10 (added during drafting of Sections 4-5): repeat the iterative VIF > 5 screening inside each outer
spatial training set, to document that the full-sample screening (01_predictors.py) does not change the
decision. Writes tables/T_vif_screening_by_training_fold.csv. No model is fitted."""
import os, json
import numpy as np, pandas as pd
import lsm_core as lc
from common import *

df, lmap = load_primary('qc119')
cont = list(lc.CONTINUOUS_CANDIDATES)

def vif_table(X):
    Z = (X - X.mean()) / X.std(); out = {}
    for c in X.columns:
        o = np.column_stack([np.ones(len(Z)), Z.drop(columns=c).values])
        b, *_ = np.linalg.lstsq(o, Z[c].values, rcond=None)
        r2 = 1 - np.sum((Z[c].values - o @ b) ** 2) / np.sum((Z[c].values - Z[c].mean()) ** 2)
        out[c] = 1 / (1 - r2)
    return pd.Series(out)

rows = []
for k, tr, te in lc.spatial_splits(df):
    cur = list(cont); removed = []
    v0 = vif_table(df.iloc[tr][cur].astype(float))
    while True:
        v = vif_table(df.iloc[tr][cur].astype(float))
        if v.max() > 5:
            removed.append((v.idxmax(), float(v.max()))); cur.remove(v.idxmax())
        else:
            break
    rows.append(dict(test_fold=k, n_training_points=len(tr), removed=';'.join(f'{a} ({b:.1f})' for a, b in removed),
                     n_removed=len(removed), max_vif_before=float(v0.max()), max_vif_after=float(v.max()),
                     min_tolerance_after=float(1 / v.max()), retained_same_as_full_sample=bool(set(cur) == set(lc.DEFAULT_FEATURES) - {'lulc_grp', 'soil_code'})))
T = pd.DataFrame(rows); T.to_csv(os.path.join(TAB, 'T_vif_screening_by_training_fold.csv'), index=False)
print(T.round(3).to_string())
