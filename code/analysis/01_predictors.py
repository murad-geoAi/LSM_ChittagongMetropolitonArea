"""01 Predictor screening: transforms, LULC merge rule, iterative VIF (>5), Spearman matrix + clustering."""
import json, os
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import lsm_core as lc
from common import *
import plotstyle as ps
import matplotlib.pyplot as plt

raw = pd.read_csv(PRIMARY_CSV)
grid_raw = pd.read_csv(GRID_CSV)

# 1. a-priori transform rule: distance variables with grid skewness > 2 get log1p (label-free)
skew = {c: float(stats.skew(grid_raw[c])) for c in ['dist_river_m', 'dist_road_m']}
log1p_vars = [c for c, s in skew.items() if s > 2]
assert log1p_vars == ['dist_road_m'], log1p_vars

# 2. LULC merge rule (classes with < 10 % of training rows -> Other)
lmap = lc.lulc_merge_map(raw)
df = lc.prepare_df(raw, lmap)
lulc_counts = raw.lulc_code.round().astype(int).value_counts().sort_index()
lulc_by_label = pd.crosstab(raw.lulc_code.round().astype(int), raw.label)
grid_lulc = grid_raw.lulc_code.round().astype(int).value_counts().sort_index()
lulc_tab = pd.DataFrame({'class': [lc.LULC_NAMES[c] for c in grid_lulc.index], 'code': grid_lulc.index,
                         'training_rows': [int(lulc_counts.get(c, 0)) for c in grid_lulc.index],
                         'training_landslides': [int(lulc_by_label[1].get(c, 0)) if c in lulc_by_label.index else 0 for c in grid_lulc.index],
                         'training_share': [lulc_counts.get(c, 0) / len(raw) for c in grid_lulc.index],
                         'grid_cells': grid_lulc.values, 'model_level': [lc.LULC_NAMES[lmap[c]] for c in grid_lulc.index]})
lulc_tab.to_csv(os.path.join(TAB, 'T_lulc_merge_rule.csv'), index=False)

# 3. iterative VIF on continuous predictors
def vif_table(X):
    out = {}
    Z = (X - X.mean()) / X.std()
    for c in X.columns:
        o = Z.drop(columns=c).values; o = np.column_stack([np.ones(len(o)), o])
        beta, *_ = np.linalg.lstsq(o, Z[c].values, rcond=None)
        r2 = 1 - np.sum((Z[c].values - o @ beta) ** 2) / np.sum((Z[c].values - Z[c].mean()) ** 2)
        out[c] = 1 / (1 - r2)
    return pd.Series(out)

cont = list(lc.CONTINUOUS_CANDIDATES)
X = df[cont].astype(float)
steps = []; removed = []
v0 = vif_table(X)
cur = list(cont)
while True:
    v = vif_table(df[cur].astype(float))
    steps.append(v)
    if v.max() > 5:
        worst = v.idxmax(); removed.append((worst, float(v.max()))); cur.remove(worst)
    else:
        break
vfin = steps[-1]
vt = pd.DataFrame({'predictor': cont, 'factor': [lc.FACTOR_OF[c] for c in cont],
                   'VIF_before': [v0[c] for c in cont], 'TOL_before': [1 / v0[c] for c in cont],
                   'VIF_after': [vfin.get(c, np.nan) for c in cont],
                   'TOL_after': [1 / vfin[c] if c in vfin else np.nan for c in cont],
                   'retained': [c in cur for c in cont]}).sort_values('VIF_before', ascending=False)
vt.to_csv(os.path.join(TAB, 'T_vif_tolerance_before_after.csv'), index=False)
print(vt.round(3).to_string())

features = cur + ['lulc_grp', 'soil_code']
# Spearman
sp_cols = cont
rho = df[sp_cols].corr(method='spearman')
rho.to_csv(os.path.join(TAB, 'T_spearman_continuous.csv'))
rho_grid = grid_raw.assign(dist_road_log1p=np.log1p(grid_raw.dist_road_m))[sp_cols].corr(method='spearman')
rho_grid.to_csv(os.path.join(TAB, 'T_spearman_continuous_gridcells.csv'))
top_pairs = []
for i, a in enumerate(sp_cols):
    for b in sp_cols[i + 1:]:
        top_pairs.append((a, b, rho.loc[a, b]))
top_pairs = sorted(top_pairs, key=lambda t: -abs(t[2]))[:6]

cfg = dict(features=features, continuous=cur, categorical=['lulc_grp', 'soil_code'],
           lulc_map={str(k): v for k, v in lmap.items()}, log1p=log1p_vars, skew_grid=skew,
           vif_removed=removed, n_rows=len(df), n_landslides=int(df.label.sum()))
json.dump(cfg, open(os.path.join(CACHE, 'predictor_config.json'), 'w'), indent=1)

save_part('01_predictors', dict(
    primary_dataset='modelling_table_qc119.csv (119 documented landslides + 151 random non-landslides, replicate 1)',
    n_landslides=int(df.label.sum()), n_nonlandslides=int((1 - df.label).sum()), prevalence=float(df.label.mean()),
    skewness_grid=skew, log1p_rule='distance variable log1p-transformed if grid skewness > 2 (label-free, a priori)',
    log1p_applied=log1p_vars, twi_skew_grid=float(stats.skew(grid_raw.twi_ln)),
    vif_before={c: float(v0[c]) for c in cont}, vif_after={c: float(vfin[c]) for c in cur},
    vif_removed=[dict(predictor=a, vif=b) for a, b in removed],
    features_final=features, n_model_columns=len(lc.transformed_feature_names(features, df)),
    model_columns=lc.transformed_feature_names(features, df),
    lulc_rule='LULC class keeps its own level if >= 10% of training rows; all others -> Other',
    lulc_levels={lc.LULC_NAMES[k]: lc.LULC_NAMES[v] for k, v in lmap.items()},
    lulc_training_counts={lc.LULC_NAMES[int(k)]: int(v) for k, v in lulc_counts.items()},
    spearman_slope_tri=float(rho.loc['slope_deg', 'tri']),
    spearman_top_pairs=[dict(a=a, b=b, rho=float(r)) for a, b, r in top_pairs]))

# ---------------- figures
# VIF / tolerance bar
fig, axs = plt.subplots(1, 2, figsize=(174 * ps.MM, 62 * ps.MM), sharey=True)
order = vt.sort_values('VIF_before')
names = [lc.FACTOR_OF[c] + (' (sin)' if c == 'aspect_sin' else ' (cos)' if c == 'aspect_cos' else '') +
         (' [log1p]' if c == 'dist_road_log1p' else '') for c in order.predictor]
yy = np.arange(len(order))
ax = axs[0]
ax.barh(yy + 0.2, order.VIF_before, height=0.38, color='#bbbbbb', label='All candidates')
ax.barh(yy - 0.2, order.VIF_after.fillna(0), height=0.38, color='#0072B2', label='After removal')
for i, (vb, r) in enumerate(zip(order.VIF_before, order.retained)):
    if not r:
        ax.text(vb + 0.3, i + 0.2, f'{vb:.1f} (removed)', va='center', fontsize=6)
ax.axvline(5, color='#D55E00', ls='--', lw=0.8); ax.text(5.3, 2.5, 'VIF = 5', color='#D55E00', fontsize=6)
ax.set_yticks(yy); ax.set_yticklabels(names); ax.set_xlabel('Variance inflation factor (VIF)')
ax.set_xlim(0, order.VIF_before.max() * 1.35); ax.legend(loc='lower right')
ps.panel_letter(ax, '(a)')
ax = axs[1]
ax.barh(yy + 0.2, order.TOL_before, height=0.38, color='#bbbbbb', label='All candidates')
ax.barh(yy - 0.2, order.TOL_after.fillna(0), height=0.38, color='#0072B2', label='After removal')
ax.axvline(0.2, color='#D55E00', ls='--', lw=0.8); ax.text(0.21, len(order) - 0.6, 'TOL = 0.2', color='#D55E00', fontsize=6)
ax.set_xlabel('Tolerance (1/VIF)'); ax.set_xlim(0, 1.05)
ps.panel_letter(ax, '(b)')
fig.tight_layout(); ps.save(fig, 'Fig_VIF_tolerance')

# Spearman matrix with hierarchical clustering order
D = 1 - np.abs(rho.values); np.fill_diagonal(D, 0)
Lk = hierarchy.linkage(squareform(D, checks=False), 'average')
fig = plt.figure(figsize=(174 * ps.MM, 92 * ps.MM))
axd = fig.add_axes([0.06, 0.12, 0.17, 0.78]); axm = fig.add_axes([0.40, 0.12, 0.45, 0.78]); axc = fig.add_axes([0.87, 0.12, 0.015, 0.78])
lab = [lc.FACTOR_OF[c] + (' sin' if c == 'aspect_sin' else ' cos' if c == 'aspect_cos' else '') for c in sp_cols]
dn = hierarchy.dendrogram(Lk, orientation='left', labels=lab, ax=axd, color_threshold=0, above_threshold_color='k',
                          no_labels=True)
axd.set_xlabel('1 − |ρ|'); axd.spines['left'].set_visible(False); axd.set_yticks([])
ordr = dn['leaves'][::-1]
R = rho.values[np.ix_(ordr, ordr)]
im = axm.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
axm.set_xticks(range(len(ordr))); axm.set_yticks(range(len(ordr)))
axm.set_xticklabels([lab[i] for i in ordr], rotation=60, ha='right', fontsize=6)
axm.set_yticklabels([lab[i] for i in ordr], fontsize=6)
for i in range(len(ordr)):
    for j in range(len(ordr)):
        axm.text(j, i, f'{R[i, j]:.2f}'.replace('0.', '.').replace('-.', '−.'), ha='center', va='center', fontsize=4.5,
                 color='white' if abs(R[i, j]) > 0.6 else 'black')
for s in axm.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, cax=axc); cb.set_label('Spearman ρ'); cb.outline.set_linewidth(0.4)
ps.panel_letter(axd, '(a)', x=0.0); ps.panel_letter(axm, '(b)', x=-0.32)
ps.save(fig, 'Fig_Spearman_clustering')
print('features', features)
