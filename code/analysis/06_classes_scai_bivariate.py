"""06 Susceptibility tiers, SCAI (resubstitution vs spatially cross-validated) and the 3x3 bivariate
susceptibility x uncertainty classification under several schemes, with agreement statistics."""
import os, json, itertools
import numpy as np, pandas as pd
import lsm_core as lc
from common import *
import plotstyle as ps
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

R = {}
sel = json.load(open(os.path.join(PARTS, '04_metrics.json')))['selection']['selected']
other = 'BLR' if sel == 'GPC' else 'GPC'
cell = pd.read_parquet(os.path.join(CACHE, 'grid_predictions.parquet'))
oof = pd.read_csv(os.path.join(CACHE, 'oof_spatial_qc119_with_unc.csv'))
res = pd.read_csv(os.path.join(CACHE, 'training_points_resub.csv'))
L_oof = oof[oof.label == 1]; L_res = res[res.label == 1]
df, lmap = load_primary('qc119')

def tier_breaks(p, scheme):
    if scheme == 'fixed': return [0.2, 0.4, 0.6, 0.8]
    if scheme == 'jenks': return lc.fisher_jenks_breaks(p, 5)
    if scheme == 'quantile': return lc.quantile_breaks(p, 5)

SCHEMES5 = ['fixed', 'jenks', 'quantile']
scai_rows = []; Rs = {}; cls5 = {}
for m in (sel, other):
    pg = cell[f'{m}_p_mean'].values
    Rs[m] = {}
    for sc in SCHEMES5:
        br = tier_breaks(pg, sc)
        cls5[(m, sc)] = lc.classify(pg, br)
        for how, pl in [('cv', L_oof['p_' + m].values), ('resub', L_res[f'{m}_p'].values)]:
            t = lc.scai_table(pg, pl, br, ps.TIER_NAMES)
            t.insert(0, 'assignment', how); t.insert(0, 'scheme', sc); t.insert(0, 'model', m)
            scai_rows.append(t)
            Rs[m][f'{sc}_{how}'] = dict(breaks=br, table=t.drop(columns=['model', 'scheme', 'assignment']).to_dict('records'))
SC = pd.concat(scai_rows, ignore_index=True)
SC.to_csv(os.path.join(TAB, 'T_SCAI_all_schemes.csv'), index=False)
R['scai'] = Rs
R['scai_primary'] = dict(model=sel, scheme='fixed', breaks=[0.2, 0.4, 0.6, 0.8], assignment='cv',
                         justification=('Fixed probability thresholds were chosen a priori: the paper argues for calibrated probabilities, '
                                        'fixed thresholds have a direct probabilistic meaning, are identical for every model and future map, '
                                        'and do not force equal areas (quantile) or depend on the shape of the map histogram (Jenks).'))
# agreement between 5-tier schemes
agr5 = []
for m in (sel,):
    for a, b in itertools.combinations(SCHEMES5, 2):
        agr5.append(dict(model=m, a=a, b=b, kappa=lc.cohen_kappa(cls5[(m, a)], cls5[(m, b)]),
                         pct_cells_changing=float(np.mean(cls5[(m, a)] != cls5[(m, b)]) * 100)))
R['tier_scheme_agreement'] = agr5
pd.DataFrame(agr5).to_csv(os.path.join(TAB, 'T_tier_scheme_agreement.csv'), index=False)
# model agreement on fixed tiers
R['tier_agreement_GPC_vs_BLR_fixed'] = dict(kappa=lc.cohen_kappa(cls5[(sel, 'fixed')], cls5[(other, 'fixed')]),
                                            weighted_kappa_linear=float(__import__('sklearn.metrics', fromlist=['x']).cohen_kappa_score(cls5[(sel, 'fixed')], cls5[(other, 'fixed')], weights='linear')),
                                            pct_cells_changing=float(np.mean(cls5[(sel, 'fixed')] != cls5[(other, 'fixed')]) * 100))
print(SC[(SC.model == sel) & (SC.scheme == 'fixed')].round(3).to_string())

# ---------------- bivariate
pg = cell[f'{sel}_p_mean'].values; ug = cell[f'{sel}_epi_sd'].values
pl_cv, ul_cv = L_oof['p_' + sel].values, L_oof['epi_sd_' + sel].values
pl_rs, ul_rs = L_res[f'{sel}_p'].values, L_res[f'{sel}_epi_sd'].values
SCH = {
    'A_quantile_terciles': (lc.quantile_breaks(pg, 3), lc.quantile_breaks(ug, 3)),
    'B_jenks': (lc.fisher_jenks_breaks(pg, 3), lc.fisher_jenks_breaks(ug, 3)),
    'C1_fixedP_uncTerciles': ([1 / 3, 2 / 3], lc.quantile_breaks(ug, 3)),
    'C2_fixedP_uncJenks': ([1 / 3, 2 / 3], lc.fisher_jenks_breaks(ug, 3)),
}
PRIMARY_BIV = 'C2_fixedP_uncJenks'
# supplementary (added after inspecting the epistemic-SD scheme, see summary): latent SD as uncertainty axis
lg = cell[f'{sel}_latent_sd'].values; ll_cv = L_oof['latent_sd_' + sel].values; ll_rs = L_res[f'{sel}_latent_sd'].values
SCH['D_fixedP_latentSDterciles_SUPPL'] = ([1 / 3, 2 / 3], lc.quantile_breaks(lg, 3))
UVAR = {k: ('lat' if k.startswith('D_') else 'epi') for k in SCH}
biv_rows = []; codes = {}; Rb = {}
for nm, (bp, bu) in SCH.items():
    ug_, uc_, ur_ = (lg, ll_cv, ll_rs) if UVAR[nm] == 'lat' else (ug, ul_cv, ul_rs)
    sc = lc.classify(pg, bp); uc = lc.classify(ug_, bu); code = sc * 3 + uc; codes[nm] = code
    s_cv = lc.classify(pl_cv, bp) * 3 + lc.classify(uc_, bu)
    s_rs = lc.classify(pl_rs, bp) * 3 + lc.classify(ur_, bu)
    Rb[nm] = dict(p_breaks=bp, unc_breaks=bu, uncertainty_variable='latent SD' if UVAR[nm] == 'lat' else 'epistemic SD', cells={})
    for s in range(3):
        for u in range(3):
            c = s * 3 + u
            r = dict(scheme=nm, susceptibility=['Low', 'Moderate', 'High'][s], uncertainty=['Low', 'Moderate', 'High'][u],
                     area_pct=float(np.mean(code == c) * 100), landslides_cv=int(np.sum(s_cv == c)),
                     landslide_pct_cv=float(np.mean(s_cv == c) * 100), landslides_resub=int(np.sum(s_rs == c)),
                     landslide_pct_resub=float(np.mean(s_rs == c) * 100))
            biv_rows.append(r); Rb[nm]['cells'][f"S{['L','M','H'][s]}_U{['L','M','H'][u]}"] = r
BV = pd.DataFrame(biv_rows); BV.to_csv(os.path.join(TAB, 'T_bivariate_cells_all_schemes.csv'), index=False)
agr = []
for a, b in itertools.combinations(SCH, 2):
    agr.append(dict(a=a, b=b, kappa=lc.cohen_kappa(codes[a], codes[b]), pct_cells_changing=float(np.mean(codes[a] != codes[b]) * 100),
                    kappa_susc_axis=lc.cohen_kappa(codes[a] // 3, codes[b] // 3), kappa_unc_axis=lc.cohen_kappa(codes[a] % 3, codes[b] % 3)))
AG = pd.DataFrame(agr); AG.to_csv(os.path.join(TAB, 'T_bivariate_scheme_agreement.csv'), index=False)
xt = pd.crosstab(pd.Series(codes['A_quantile_terciles'], name='A_quantile_terciles'), pd.Series(codes[PRIMARY_BIV], name=PRIMARY_BIV))
xt.to_csv(os.path.join(TAB, 'T_bivariate_crosstab_quantile_vs_primary.csv'))
R['bivariate'] = dict(model=sel, uncertainty_axis='epistemic SD of p (probability scale, unnormalised)',
                      primary_scheme=PRIMARY_BIV, schemes=Rb, agreement=AG.to_dict('records'),
                      note=('Landslide shares: cv = each landslide classified with its spatial-OOF predictive mean and epistemic SD '
                            '(fold model never saw it; fold models are trained on fewer points so OOF epistemic SD is systematically larger); '
                            'resub = deployed full-data model. Class breaks always from the full-data map.'),
                      oof_vs_full_epi_sd_median=dict(oof=float(np.median(ul_cv)), full_at_landslides=float(np.median(ul_rs)), grid=float(np.median(ug))))
print(BV[BV.scheme == PRIMARY_BIV].round(2).to_string()); print(AG.round(3).to_string())
from scipy import stats as _st
R['bivariate']['grid_spearman'] = dict(p_vs_epiSD=float(_st.spearmanr(pg, ug)[0]), p_vs_latentSD=float(_st.spearmanr(pg, lg)[0]),
                                       epiSD_vs_latentSD=float(_st.spearmanr(ug, lg)[0]))
R['bivariate']['supplementary_scheme_note'] = ('D_fixedP_latentSDterciles_SUPPL was added after inspecting the primary scheme '
                                                '(not pre-specified): it uses latent SD, which is nearly independent of pi_bar.')
save_part('06_classes', R)

# ================= figures
outline = ps.aoi_outline(AOI)
def basemap(ax, left=True, arrow=True, bar=True):
    ps.lonlat_ticks(ax, labels_left=left); ps.draw_outline(ax, outline, lw=0.4)
    if arrow: ps.north_arrow(ax, x=0.85, y=0.88)
    if bar: ps.scale_bar(ax, 2000)

# SCAI figure: 3 schemes, selected model
fig, axs = plt.subplots(1, 3, figsize=(174 * ps.MM, 62 * ps.MM), sharey=True)
for ax, sc, l in zip(axs, SCHEMES5, ['(a)', '(b)', '(c)']):
    t = SC[(SC.model == sel) & (SC.scheme == sc) & (SC.assignment == 'cv')]
    tr = SC[(SC.model == sel) & (SC.scheme == sc) & (SC.assignment == 'resub')]
    x = np.arange(5)
    ax.bar(x - 0.2, t.area_pct, 0.38, color='#bbbbbb', label='Area %')
    ax.bar(x + 0.2, t.landslide_pct, 0.38, color=ps.TIER_COLORS, edgecolor='#333333', lw=0.4, label='Landslide % (spatially cross-validated)')
    ax.plot(x + 0.2, tr.landslide_pct, 'D', ms=2.6, mfc='none', mec='black', mew=0.6, label='Landslide % (resubstitution)')
    ymax = max(t.area_pct.max(), t.landslide_pct.max(), tr.landslide_pct.max())
    for xi, (s, s2) in enumerate(zip(t.scai, tr.scai)):
        fm = lambda v: '∞' if not np.isfinite(v) else (f'{v:.2f}' if v < 10 else f'{v:.1f}'); s_ = fm(s); s2_ = fm(s2)
        ax.text(xi, 104, f'{s_}\n({s2_})', ha='center', va='bottom', fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(['VL', 'L', 'M', 'H', 'VH'])
    name = {'fixed': 'Fixed 0.2/0.4/0.6/0.8', 'jenks': 'Fisher–Jenks', 'quantile': 'Quantile (quintiles)'}[sc]
    ax.text(0.02, 0.72, name, transform=ax.transAxes, va='top', ha='left', fontsize=6.5, fontweight='bold')
    ax.set_xlabel('Susceptibility class'); ps.panel_letter(ax, l)
    ax.set_ylim(0, 136)
axs[0].set_ylabel('Percentage (%)')
axs[0].text(-0.5, 126, 'SCAI = area % / landslide %: cross-validated (resubstitution)', fontsize=6, va='bottom')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor='#bbbbbb', label='Area %'), Patch(facecolor=ps.TIER_COLORS[3], edgecolor='#333333', label='Landslide % (spatially cross-validated)'),
                    plt.Line2D([], [], marker='D', ls='', mfc='none', mec='black', ms=3, label='Landslide % (resubstitution)')],
           loc='lower center', ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1)); ps.save(fig, 'Fig_SCAI')

PAL = np.array([['#e8e8e8', '#b0d5df', '#64acbe'], ['#e4acac', '#ad9ea5', '#627f8c'], ['#c85a5a', '#985356', '#574249']])
cmap9 = mcolors.ListedColormap(PAL.reshape(-1)); norm9 = mcolors.BoundaryNorm(np.arange(-0.5, 9.5), 9)

def legend3(ax, bp, bu, fs=5.5, ulab='Epistemic SD'):
    for s in range(3):
        for u in range(3):
            ax.add_patch(plt.Rectangle((u, s), 1, 1, color=PAL[s, u]))
    ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.set_aspect('equal')
    ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])
    ax.set_xticklabels(['', f'{bu[0]:.2f}', f'{bu[1]:.2f}', ''], fontsize=fs)
    ax.set_yticklabels(['', f'{bp[0]:.2f}', f'{bp[1]:.2f}', ''], fontsize=fs)
    ax.set_xlabel(ulab + ' →', fontsize=fs + 0.5, labelpad=1); ax.set_ylabel('Susceptibility π̄ →', fontsize=fs + 0.5, labelpad=1)
    ax.tick_params(length=1.5, pad=1)
    for s_ in ax.spines.values(): s_.set_visible(False)

bp, bu = SCH[PRIMARY_BIV]
fig = plt.figure(figsize=(120 * ps.MM, 118 * ps.MM))
ax = fig.add_axes([0.08, 0.07, 0.5, 0.9])
ax.imshow(ps.grid_to_array(cell.row, cell.col, codes[PRIMARY_BIV]), extent=ps.EXTENT, cmap=cmap9, norm=norm9, interpolation='nearest')
lsx = df[df.label == 1]
ax.scatter(lsx.x_utm, lsx.y_utm, s=2, c='black', marker='^', linewidths=0, zorder=6)
basemap(ax)
axl = fig.add_axes([0.68, 0.62, 0.22, 0.22]); legend3(axl, bp, bu)
t = BV[BV.scheme == PRIMARY_BIV]
# legend table in words: class (susceptibility, uncertainty) on the left, area % / cross-validated landslide % on the right
fig.text(0.62, 0.56, 'Susceptibility, uncertainty', fontsize=5.8, va='top', fontweight='bold')
fig.text(0.985, 0.532, 'Area % / landslides % (cross-validated)', fontsize=5.5, va='top', ha='right')
for k, r in enumerate(t.itertuples()):
    yk = 0.495 - k * 0.033
    fig.text(0.62, yk, f"{r.susceptibility}, {r.uncertainty.lower()}", fontsize=5.8, va='top')
    fig.text(0.985, yk, f"{r.area_pct:.1f} / {r.landslide_pct_cv:.1f}", fontsize=5.8, va='top', ha='right')
fig.text(0.62, 0.16, '▲ documented landslide (n = 119)', fontsize=6)
ps.save(fig, 'Fig_bivariate_map')

fig, axs = plt.subplots(1, 5, figsize=(174 * ps.MM, 88 * ps.MM))
for j, (nm, (bp_, bu_)) in enumerate(SCH.items()):
    ax = axs[j]
    ax.imshow(ps.grid_to_array(cell.row, cell.col, codes[nm]), extent=ps.EXTENT, cmap=cmap9, norm=norm9, interpolation='nearest')
    basemap(ax, left=(j == 0), arrow=(j == 0), bar=(j == 0))
    axl = ax.inset_axes([0.25, -0.36, 0.5, 0.22]); legend3(axl, bp_, bu_, fs=4.8, ulab='Latent SD' if UVAR[nm] == 'lat' else 'Epistemic SD')
    lab = {'A_quantile_terciles': 'Quantile terciles', 'B_jenks': 'Fisher–Jenks', 'C1_fixedP_uncTerciles': 'Fixed p + SD terciles',
           'C2_fixedP_uncJenks': 'Fixed p + SD Jenks (primary)', 'D_fixedP_latentSDterciles_SUPPL': 'Fixed p + latent-SD terciles'}[nm]
    ax.text(0.5, 1.012, lab, transform=ax.transAxes, ha='center', va='bottom', fontsize=5.2)
    ps.panel_letter(ax, f'({"abcde"[j]})', x=0.0, y=1.06)
fig.subplots_adjust(wspace=0.08, bottom=0.27); ps.save(fig, 'FigS_bivariate_schemes')
print('done 06')


