"""Check fold sizes and train/test separation for every non-landslide draw, not only the primary one."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_common import *
import pandas as pd
from scipy.spatial import cKDTree
T = os.path.join(DS, 'tables'); K = pd.read_csv(os.path.join(T, 'landslides_clean.csv')); N = pd.read_csv(os.path.join(T, 'nonlandslide_replicates.csv'))
ex = lambda s, k: str(k) in str(s).split(';'); out = []
for (st, rp), g in N.groupby(['strategy', 'replicate']):
    M = pd.concat([K, g], ignore_index=True)
    for k in range(1, 6):
        te = M[M.spatial_fold == k]; tr = M[(M.spatial_fold != k) & ~M.exclude_from_training_when_testing_fold.map(lambda s: ex(s, k))]
        out.append(dict(strategy=st, replicate=rp, test_fold=k, test_nonlandslides=int((te.label == 0).sum()), train_landslides=int((tr.label == 1).sum()), train_nonlandslides=int((tr.label == 0).sum()), closest_train_test_m=round(float(cKDTree(te[['x_utm', 'y_utm']].values).query(tr[['x_utm', 'y_utm']].values)[0].min()), 1)))
d = pd.DataFrame(out); d.to_csv(os.path.join(DS, 'qa', 'replicate_fold_sizes.csv'), index=False)
print(d.groupby('strategy')[['test_nonlandslides', 'train_landslides', 'train_nonlandslides', 'closest_train_test_m']].agg(['min', 'max']).to_string())
print('descriptive medians'); M = pd.read_csv(os.path.join(T, 'modelling_table.csv'))
print(M.groupby('label')[['elevation_m', 'slope_deg', 'ndvi', 'dist_river_m', 'dist_road_m']].median().round(2).to_string())
g = N[(N.strategy == 'terrain_matched') & (N.replicate == 1)]; print('terrain-matched median', g[['elevation_m', 'slope_deg', 'ndvi', 'dist_river_m', 'dist_road_m']].median().round(2).to_dict())
