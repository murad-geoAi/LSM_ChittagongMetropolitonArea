"""18 Collect every sensitivity table (tables/S_*.csv) and run part (cache/sensitivity/parts/*.json) into
analysis/sensitivity_results.json."""
import os, glob, json, importlib
import pandas as pd
su = importlib.import_module('10_sens_util')
import lsm_core as lc

out = dict(_readme=('Sensitivity analyses A-F (scripts 10-17). Every table in tables/S_*.csv is included verbatim '
                    'as records. Pooled spatial out-of-fold metrics at threshold 0.5; ECE = 10 equal-width bins; '
                    'buffered spatial 5-fold CV (500 m exclusion); seed 20261108.'),
           versions=lc.versions(), settings=dict(models=list(su.MODELS5), metrics=su.METRICS, features=su.F,
                                                 fixed_class_breaks=su.FIXED_BREAKS, episd_class_breaks_C2=su.EPI_SD_BREAKS_C2,
                                                 bootstrap='paired stratified, 2000 reps, seed 20261108, percentile 95% CI'),
           runs={}, tables={})
for fn in sorted(glob.glob(os.path.join(su.SPARTS, '*.json'))):
    out['runs'][os.path.basename(fn)[:-5]] = json.load(open(fn))
for fn in sorted(glob.glob(os.path.join(su.TAB, 'S_*.csv'))):
    out['tables'][os.path.basename(fn)[:-4]] = pd.read_csv(fn).to_dict('records')
json.dump(su._clean(out), open(os.path.join(su.ROOT, 'sensitivity_results.json'), 'w'), indent=1, cls=su.NpEnc)
print(len(out['tables']), 'tables;', len(out['runs']), 'parts')
