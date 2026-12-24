"""09 Merge results_parts/*.json into results.json (+ versions, settings, dataset provenance)."""
import os, json, glob
import lsm_core as lc
from common import *

out = dict(
    _readme=('All numbers from the PRIMARY dataset (modelling_table_qc119.csv: 119 documented landslides + 151 random '
             'non-landslides, replicate 1) unless a key contains "all151" (sensitivity: all 151 landslides incl. the 32 '
             'positional-QC exclusions). Pooled spatial OOF = out-of-fold predictions from the 5 provided spatial folds with the '
             '500 m exclusion rule. CIs: 2000-replicate stratified bootstrap (percentile) unless labelled block.'),
    versions=lc.versions(),
    settings=dict(master_seed=lc.MASTER_SEED, models=lc.MODEL_ORDER, supplementary_models=['GPC-ARD'],
                  blr='Gaussian prior N(0, 1/alpha) on standardised coefficients (incl. 0/1 one-hot), flat intercept; MAP by Newton; '
                      'Laplace posterior; alpha by Laplace-evidence maximisation over log10 alpha in [-4,4]; predictive by 64-node Gauss-Hermite',
                  gpc=f'sklearn GaussianProcessClassifier (Laplace), ConstantKernel(1,(1e-2,1e3)) x Matern(nu=2.5, isotropic, l=1,(1e-2,1e3)), '
                      f'n_restarts_optimizer={lc.GPC_RESTARTS}, max_iter_predict=200',
                  lr_l2=f'LogisticRegression (L2, lbfgs), C grid logspace(-3,3,13), inner 5-fold StratifiedGroupKFold by block_id, scoring neg Brier',
                  rf=f'RandomForest {lc.RF_TREES} trees, grid min_samples_leaf {{1,3,5,10}} x max_features {{sqrt,0.5}}, inner grouped CV, neg Brier; raw vote probabilities',
                  rf_cal='same tuned RF wrapped in CalibratedClassifierCV(method sigmoid|isotonic, cv = the inner grouped splits, ensemble=True); sigmoid (Platt) pre-specified as primary RF-cal',
                  preprocessing='StandardScaler on continuous inside each training fold (Pipeline); one-hot (full dummy set) LULC (merged) and soil; dist_road log1p',
                  youden='threshold maximising Youden J on inner grouped-CV OOF predictions within each outer training fold',
                  random_cv='StratifiedKFold 5 x 10 repeats (seeds master+rep); inner tuning folds also random'),
)
for f in sorted(glob.glob(os.path.join(PARTS, '*.json'))):
    out[os.path.basename(f)[:-5]] = json.load(open(f))
json.dump(out, open(os.path.join(ROOT, 'results.json'), 'w'), indent=1, cls=NpEnc)
print('keys', list(out))
