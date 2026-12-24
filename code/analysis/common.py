"""Paths + loaders shared by the numbered run scripts (not needed when importing lsm_core)."""
import json
import os
import numpy as np
import pandas as pd
import lsm_core as lc

ROOT = lc.DEFAULT_PATHS['out']
DS = lc.DEFAULT_PATHS['dataset']
PKG = lc.DEFAULT_PATHS['pkg']
TAB = os.path.join(ROOT, 'tables'); FIG = os.path.join(ROOT, 'figures')
CACHE = os.path.join(ROOT, 'cache'); PARTS = os.path.join(ROOT, 'results_parts')
DATA = PKG
PRIMARY_CSV = os.path.join(DATA, 'modelling_table_qc119.csv')          # PRIMARY: 119 documented landslides
ALL151_CSV = os.path.join(DATA, 'modelling_table_151_with_attributes.csv')  # SENSITIVITY: all 151
GRID_CSV = os.path.join(DS, 'tables', 'prediction_grid.csv')
STACK = os.path.join(DS, 'rasters', 'factor_stack_30m.tif')
AOI = os.path.join(PKG, 'boundaries', 'AOI_boundary_EPSG4326.geojson')
for d in (TAB, FIG, CACHE, PARTS):
    os.makedirs(d, exist_ok=True)


def predictor_config():
    p = os.path.join(CACHE, 'predictor_config.json')
    return json.load(open(p)) if os.path.exists(p) else None


def load_primary(which='qc119'):
    raw = pd.read_csv(PRIMARY_CSV if which == 'qc119' else ALL151_CSV)
    cfg = predictor_config()
    lmap = {int(k): v for k, v in cfg['lulc_map'].items()} if cfg else lc.lulc_merge_map(raw)
    return lc.prepare_df(raw, lmap), lmap


def load_grid(lmap):
    g = pd.read_csv(GRID_CSV)
    return lc.prepare_df(g, lmap)


def features():
    return predictor_config()['features']


class NpEnc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.bool_,)): return bool(o)
        return str(o)


def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o): return None if np.isnan(o) else ('inf' if o > 0 else '-inf')
    if isinstance(o, np.floating): return _clean(float(o))
    return o


def save_part(name, obj):
    json.dump(_clean(obj), open(os.path.join(PARTS, f'{name}.json'), 'w'), indent=1, cls=NpEnc)
