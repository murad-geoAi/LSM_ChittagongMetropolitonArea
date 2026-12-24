"""07b Explainability figures from the cached outputs of 07_explain.py (no recomputation of SHAP)."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
import joblib
import lsm_core as lc
from common import *
import plotstyle as ps
import matplotlib.pyplot as plt

F = features()
df, lmap = load_primary('qc119')
sel = json.load(open(os.path.join(PARTS, '04_metrics.json')))['selection']['selected']
fm = joblib.load(os.path.join(CACHE, 'final_models_qc119.joblib'))[sel]
imp = pd.read_csv(os.path.join(TAB, f'T_importance_{sel}_shap_perm_stability.csv'), index_col=0)
SF = pd.read_csv(os.path.join(TAB, f'T_shap_{sel}_prob_factor_level_per_point.csv')).drop(columns='point_id')
STr = imp[[c for c in imp.columns if c.startswith('rank_fold') and c[-1].isdigit()]]
W = json.load(open(os.path.join(PARTS, '07_explain.json')))['rank_agreement']['kendall_W_fold_rankings']
clf = fm.est.named_steps['clf']; pre = fm.est.named_steps['prep']
predict = lambda d: clf.predict_proba(pre.transform(d[F]))[:, 1]

raw = df.copy()
raw['aspect'] = np.degrees(np.arctan2(raw.aspect_sin, raw.aspect_cos)) % 360
VAL = {'Elevation': 'elevation_m', 'Slope': 'slope_deg', 'Curvature': 'curvature', 'SPI': 'spi_ln', 'TWI': 'twi_ln', 'NDVI': 'ndvi',
       'Precipitation': 'precip_mm', 'Drainage density': 'drainage_density_km_km2', 'Distance to river': 'dist_river_m',
       'Distance to road': 'dist_road_log1p', 'Aspect': 'aspect_cos', 'LULC': None, 'Soil texture': None}
UNIT = {'Elevation': 'Elevation (m)', 'Slope': 'Slope (°)', 'Curvature': 'Curvature (1/100 m)', 'SPI': 'ln SPI', 'TWI': 'ln TWI',
        'NDVI': 'NDVI', 'Precipitation': 'Precipitation (mm/yr)', 'Drainage density': 'Drainage density (km/km²)',
        'Distance to river': 'Distance to river (m)', 'Distance to road': 'ln(1 + distance to road, m)', 'Aspect': 'Aspect (°)'}
order = imp.index.tolist()
PAL3 = ['#009E73', '#E69F00', '#56B4E9']

# --- beeswarm + mean|SHAP| + permutation (3 panels sharing the factor axis)
fig, axs = plt.subplots(1, 3, figsize=(174 * ps.MM, 80 * ps.MM), sharey=True, gridspec_kw=dict(width_ratios=[1.6, 0.8, 0.8]))
ax = axs[0]; rng = np.random.default_rng(1)
yy = np.arange(len(order))[::-1]
for y0, f in zip(yy, order):
    v = SF[f].values; yj = y0 + rng.uniform(-0.28, 0.28, len(v))
    if VAL[f] is not None:
        c = stats.rankdata(raw[VAL[f]]) / len(raw)
        sc = ax.scatter(v, yj, c=c, cmap='coolwarm', s=3, lw=0, vmin=0, vmax=1)
    else:
        codes = raw['lulc_grp' if f == 'LULC' else 'soil_code']; cats = sorted(codes.unique())
        nm = lc.LULC_NAMES if f == 'LULC' else lc.SOIL_NAMES
        for ci, cv in enumerate(cats):
            mk = (codes == cv).values
            ax.scatter(v[mk], yj[mk], color=PAL3[ci], s=3, lw=0, label=f'{f}: {nm[cv]}')
ax.axvline(0, color='#999999', lw=0.5)
ax.set_yticks(yy); ax.set_yticklabels(order)
ax.set_xlabel(f'SHAP value ({sel} predictive probability)')
ax.legend(loc='upper left', bbox_to_anchor=(-0.02, -0.13), fontsize=5, ncol=3, markerscale=2, handletextpad=0.1, columnspacing=0.6, frameon=False)
cax = ax.inset_axes([0.70, 0.14, 0.27, 0.025])
cb = fig.colorbar(sc, cax=cax, orientation='horizontal'); cb.set_label('Factor value (rank)', fontsize=5, labelpad=1); cb.ax.tick_params(labelsize=5)
cb.set_ticks([0, 1]); cb.set_ticklabels(['low', 'high'])
ps.panel_letter(ax, '(a)')
ax = axs[1]
ax.barh(yy, imp.mean_abs_shap_prob, 0.6, color='#0072B2')
ax.set_xlabel('Mean |SHAP|')
ps.panel_letter(ax, '(b)')
ax = axs[2]
cols = ['#E69F00' if v > 0 else '#bbbbbb' for v in imp.perm_d_auc]
ax.barh(yy, imp.perm_d_auc, 0.6, xerr=imp.perm_d_auc_sd, color=cols, error_kw=dict(lw=0.5, capsize=1))
ax.axvline(0, color='#666666', lw=0.5)
ax.set_xlabel('Drop in spatial-OOF AUC\nwhen permuted (30 reps)')
ps.panel_letter(ax, '(c)')
fig.tight_layout(w_pad=0.6); ps.save(fig, 'Fig_SHAP_permutation_importance')

# --- dependence + PDP for the top 4 factors
top = order[:4]
fig, axs = plt.subplots(1, 4, figsize=(174 * ps.MM, 50 * ps.MM))
for ax, f, l in zip(axs, top, ['(a)', '(b)', '(c)', '(d)']):
    ax2 = ax.twinx()
    if f in ('LULC', 'Soil texture'):
        col = 'lulc_grp' if f == 'LULC' else 'soil_code'
        cats = sorted(raw[col].unique()); names = [(lc.LULC_NAMES if f == 'LULC' else lc.SOIL_NAMES)[c] for c in cats]
        ax.boxplot([SF[f][raw[col] == c].values for c in cats], widths=0.5, showfliers=False)
        ax.set_xticks(range(1, len(cats) + 1)); ax.set_xticklabels(names, fontsize=6)
        pdv = []
        for c in cats:
            d = df.copy(); d[col] = c; pdv.append(predict(d).mean())
        ax2.plot(range(1, len(cats) + 1), pdv, 'o-', color='#D55E00', ms=3, lw=0.8)
    else:
        xv = raw['aspect'] if f == 'Aspect' else raw[VAL[f]]
        ax.scatter(xv, SF[f], s=3, lw=0, color='#0072B2', alpha=0.7)
        if f == 'Aspect':
            g = np.linspace(0, 360, 37); pdv = []
            for gv in g:
                d = df.copy(); d['aspect_sin'] = np.sin(np.radians(gv)); d['aspect_cos'] = np.cos(np.radians(gv)); pdv.append(predict(d).mean())
            ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(['N', 'E', 'S', 'W', 'N'])
        else:
            col = VAL[f]; g = np.linspace(*np.quantile(df[col], [0.02, 0.98]), 40); pdv = []
            for gv in g:
                d = df.copy(); d[col] = gv; pdv.append(predict(d).mean())
        ax2.plot(g, pdv, color='#D55E00', lw=1.0)
        ax.set_xlabel(UNIT[f], fontsize=7)
    ax2.set_ylim(0, 1); ax2.tick_params(labelsize=6, colors='#D55E00'); ax2.spines['right'].set_visible(True)
    if l == '(d)': ax2.set_ylabel('Partial dependence (mean π̄)', color='#D55E00', fontsize=6.5)
    ax.axhline(0, color='#999999', lw=0.4)
    if l == '(a)': ax.set_ylabel('SHAP value (probability)', fontsize=7)
    ax.tick_params(labelsize=6); ps.panel_letter(ax, l)
fig.tight_layout(); ps.save(fig, 'Fig_SHAP_dependence_PDP')

# --- SHAP rank stability across the 5 spatial-fold models
fig, ax = plt.subplots(figsize=(88 * ps.MM, 62 * ps.MM))
for i, f in enumerate(order):
    rr = STr.loc[f].values
    ax.plot(i + np.linspace(-0.15, 0.15, len(rr)), rr, 'o', color='#777777', ms=2.5, mfc='none', mew=0.6)
    ax.plot(i, imp.loc[f, 'rank_shap_prob'], 's', color='#0072B2', ms=3.2)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=55, ha='right', fontsize=6)
ax.set_ylabel('Rank of mean |SHAP|'); ax.invert_yaxis()
ax.text(1.0, 1.02, f"○ 5 spatial-fold models   ■ deployed model;  Kendall's W = {W:.2f}", transform=ax.transAxes, ha='right', va='bottom', fontsize=6)
fig.tight_layout(); ps.save(fig, 'FigS_SHAP_rank_stability')
print('done 07b')
