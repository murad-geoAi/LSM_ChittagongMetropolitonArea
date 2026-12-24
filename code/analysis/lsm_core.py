"""
lsm_core.py -- reusable modelling core for the Chattogram landslide susceptibility study.

All functions take dataframes + feature lists; no function hard-codes a path.
(DEFAULT_PATHS is only a convenience for the run scripts.)

Main entry points
-----------------
prepare_df(df, lulc_map)                 deterministic, label-free feature derivation
lulc_merge_map(df_train)                 rare-class merge rule (fixed on the training table)
spatial_splits(df)                       outer spatial folds honouring the 500 m exclusion column
run_spatial_cv(df, features, models)     pooled OOF predictions + metrics (+ fold models)
run_random_cv(df, features, models)      repeated stratified random CV
fit_final_and_map(df, features, grid)    refit Bayesian models on all data -> per-cell arrays
binary_metrics / ece / calibration_slope_intercept / brier_decomposition
bootstrap_indices / bootstrap_metric_table / delong_test / mcnemar_exact
gpc_latent / decompose_uncertainty       GPC latent posterior + probability-scale decomposition
fisher_jenks_breaks / classify / scai_table
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import optimize, stats
from scipy.linalg import solve, cho_factor, cho_solve
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MASTER_SEED = 20261108

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_DATA = os.environ.get('LSM_DATA', os.path.join(_REPO, 'data'))   # see data/README.md
DEFAULT_PATHS = dict(
    pkg=_DATA,
    dataset=os.path.join(_DATA, 'dataset'),
    out=os.path.join(_REPO, 'results'),
)

# ----------------------------------------------------------------------------- predictors
CONTINUOUS_CANDIDATES = ['elevation_m', 'slope_deg', 'curvature', 'spi_ln', 'twi_ln', 'tri',
                         'ndvi', 'precip_mm', 'drainage_density_km_km2', 'dist_river_m',
                         'dist_road_log1p', 'aspect_sin', 'aspect_cos']
CATEGORICAL = {'lulc_grp', 'soil_code', 'lulc_code'}
# Primary feature set after the VIF rule (01_predictors.py verifies/derives this; TRI removed)
DEFAULT_FEATURES = ['elevation_m', 'slope_deg', 'curvature', 'spi_ln', 'twi_ln', 'ndvi',
                    'precip_mm', 'drainage_density_km_km2', 'dist_river_m', 'dist_road_log1p',
                    'aspect_sin', 'aspect_cos', 'lulc_grp', 'soil_code']

FACTOR_OF = {  # model input column -> conditioning factor (for grouped importance)
    'elevation_m': 'Elevation', 'slope_deg': 'Slope', 'curvature': 'Curvature', 'spi_ln': 'SPI',
    'twi_ln': 'TWI', 'tri': 'TRI', 'ndvi': 'NDVI', 'precip_mm': 'Precipitation',
    'drainage_density_km_km2': 'Drainage density', 'dist_river_m': 'Distance to river',
    'dist_road_log1p': 'Distance to road', 'dist_road_m': 'Distance to road',
    'aspect_sin': 'Aspect', 'aspect_cos': 'Aspect', 'lulc_grp': 'LULC', 'lulc_code': 'LULC',
    'soil_code': 'Soil texture'}

LULC_NAMES = {1: 'Water', 2: 'Trees', 4: 'Flooded vegetation', 5: 'Crops', 7: 'Built area',
              8: 'Barren', 11: 'Rangeland', 99: 'Other'}
SOIL_NAMES = {4: 'Sandy loam', 6: 'Loam', 7: 'Clay loam'}
OTHER_CODE = 99


def lulc_merge_map(df_train: pd.DataFrame, min_share: float = 0.10, all_codes=(1, 2, 4, 5, 7, 8, 11)):
    """Rule (fixed a priori, label-free): a LULC class keeps its own level only if it holds
    >= min_share (10 %) of the rows of the training table; every other class (including classes
    absent from training but present in the grid) is merged into 'Other' (code 99)."""
    share = df_train['lulc_code'].round().astype(int).value_counts(normalize=True)
    keep = sorted(int(c) for c, s in share.items() if s >= min_share)
    return {int(c): (int(c) if int(c) in keep else OTHER_CODE) for c in all_codes}


def prepare_df(df: pd.DataFrame, lulc_map: dict) -> pd.DataFrame:
    """Deterministic, label-free derivations (safe to apply before splitting):
    dist_road_log1p = log1p(dist_road_m)  (a-priori rule: distance variable with grid skewness > 2)
    lulc_grp        = merged LULC code via lulc_map."""
    d = df.copy()
    d['dist_road_log1p'] = np.log1p(d['dist_road_m'].astype(float))
    d['lulc_grp'] = d['lulc_code'].round().astype(int).map(lulc_map).fillna(OTHER_CODE).astype(int)
    d['soil_code'] = d['soil_code'].round().astype(int)
    return d


def split_features(features):
    cont = [f for f in features if f not in CATEGORICAL]
    cat = [f for f in features if f in CATEGORICAL]
    return cont, cat


def make_preprocessor(features, df_levels: pd.DataFrame):
    """StandardScaler on continuous (fitted inside each training fold via Pipeline);
    one-hot (full dummy set, 0/1, not scaled) on categoricals with levels fixed from df_levels."""
    cont, cat = split_features(features)
    tr = [('num', StandardScaler(), cont)]
    if cat:
        cats = [sorted(df_levels[c].unique().tolist()) for c in cat]
        tr.append(('cat', OneHotEncoder(categories=cats, handle_unknown='ignore',
                                        sparse_output=False), cat))
    return ColumnTransformer(tr, remainder='drop', verbose_feature_names_out=False)


def transformed_feature_names(features, df_levels):
    cont, cat = split_features(features)
    names = list(cont)
    for c in cat:
        names += [f'{c}={v}' for v in sorted(df_levels[c].unique().tolist())]
    return names


def factor_of_column(col):
    base = col.split('=')[0]
    return FACTOR_OF.get(base, base)


# ----------------------------------------------------------------------------- BLR (Laplace)
class BayesianLogisticLaplace(ClassifierMixin, BaseEstimator):
    """Bayesian logistic regression, Gaussian prior N(0, alpha^-1 I) on (standardised) coefficients,
    flat prior on the intercept. Posterior by Laplace approximation at the MAP (Newton/IRLS).
    alpha chosen by maximising the Laplace approximation of the marginal likelihood (evidence)
    over log10(alpha) in [-4, 4] (coarse grid + bounded Brent refinement), unless alpha is given.
    Predictive p = E[sigmoid(f)], f ~ N(x'w, x' Sigma x), by Gauss-Hermite quadrature (n_gh nodes)."""

    def __init__(self, alpha=None, n_gh=64, max_iter=100, tol=1e-10):
        self.alpha = alpha
        self.n_gh = n_gh
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def _aug(X):
        return np.column_stack([np.ones(len(X)), X])

    def _map(self, Xa, y, alpha, w0=None):
        D = Xa.shape[1]
        prior = np.full(D, alpha); prior[0] = 0.0
        w = np.zeros(D) if w0 is None else w0.copy()
        for _ in range(self.max_iter):
            f = Xa @ w; p = expit(f)
            g = Xa.T @ (y - p) - prior * w
            Wd = p * (1 - p)
            H = (Xa * Wd[:, None]).T @ Xa + np.diag(prior) + 1e-10 * np.eye(D)
            step = np.linalg.solve(H, g)
            w = w + step
            if np.max(np.abs(step)) < self.tol:
                break
        f = Xa @ w; p = expit(f); Wd = p * (1 - p)
        H = (Xa * Wd[:, None]).T @ Xa + np.diag(prior) + 1e-10 * np.eye(D)
        return w, H

    def _log_evidence(self, Xa, y, alpha, w0=None):
        w, H = self._map(Xa, y, alpha, w0)
        f = Xa @ w
        loglik = np.sum(y * f - np.logaddexp(0, f))
        beta = w[1:]; d = beta.size
        logprior = 0.5 * d * np.log(alpha / (2 * np.pi)) - 0.5 * alpha * beta @ beta
        sign, logdet = np.linalg.slogdet(H)
        D = Xa.shape[1]
        # flat intercept prior contributes an alpha-independent constant (dropped)
        return loglik + logprior + 0.5 * D * np.log(2 * np.pi) - 0.5 * logdet, w

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.classes_ = np.array([0, 1])
        Xa = self._aug(X)
        if self.alpha is None:
            grid = np.linspace(-4, 4, 33)
            ev = [self._log_evidence(Xa, y, 10 ** g)[0] for g in grid]
            i = int(np.argmax(ev))
            lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
            res = optimize.minimize_scalar(lambda g: -self._log_evidence(Xa, y, 10 ** g)[0],
                                           bounds=(lo, hi), method='bounded',
                                           options=dict(xatol=1e-4))
            self.alpha_ = float(10 ** res.x)
            self.evidence_grid_ = (grid, np.array(ev))
            self.alpha_at_bound_ = bool(i in (0, len(grid) - 1))
        else:
            self.alpha_ = float(self.alpha)
        self.log_evidence_, _ = self._log_evidence(Xa, y, self.alpha_)
        w, H = self._map(Xa, y, self.alpha_)
        self.coef_map_ = w
        self.cov_ = np.linalg.inv(H)
        self.cov_ = 0.5 * (self.cov_ + self.cov_.T)
        self.n_features_in_ = X.shape[1]
        return self

    def latent(self, X):
        Xa = self._aug(np.asarray(X, float))
        mu = Xa @ self.coef_map_
        var = np.einsum('ij,jk,ik->i', Xa, self.cov_, Xa)
        return mu, np.maximum(var, 0.0)

    def predict_proba(self, X):
        mu, var = self.latent(X)
        p = gh_expect_sigmoid(mu, var, self.n_gh)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ----------------------------------------------------------------------------- GPC helpers
def gpc_binary_estimator(gpc):
    """Return the fitted _BinaryGaussianProcessClassifierLaplace inside a GaussianProcessClassifier."""
    return gpc.base_estimator_


def gpc_latent(gpc, Z):
    """Latent posterior mean and variance at Z (already preprocessed), replicating
    sklearn _BinaryGaussianProcessClassifierLaplace (GPML Alg. 3.2, lines 4-6)."""
    be = gpc_binary_estimator(gpc)
    K_star = be.kernel_(be.X_train_, Z)
    f_mean = K_star.T.dot(be.y_train_ - be.pi_)
    v = solve(be.L_, be.W_sr_[:, None] * K_star)
    f_var = be.kernel_.diag(Z) - np.einsum('ij,ij->j', v, v)
    return f_mean, np.maximum(f_var, 0.0)


_LAMBDAS = np.array([0.41, 0.4, 0.37, 0.44, 0.39])[:, None]
_COEFS = np.array([-1854.8214151, 3516.89893646, 221.29346712, 128.12323805, -2010.49422654])[:, None]


def sklearn_erf_predictive(f_mean, f_var):
    """sklearn's 5-erf approximation of E[sigmoid(f)] (Williams & Barber 1998), for verification."""
    from scipy.special import erf
    alpha = 1 / (2 * f_var)
    gamma = _LAMBDAS * f_mean
    integrals = (np.sqrt(np.pi / alpha) * erf(gamma * np.sqrt(alpha / (alpha + _LAMBDAS ** 2)))
                 / (2 * np.sqrt(f_var * 2 * np.pi)))
    return (_COEFS * integrals).sum(axis=0) + 0.5 * _COEFS.sum()


def gh_expect_sigmoid(mu, var, n=64):
    x, w = np.polynomial.hermite.hermgauss(n)
    f = mu[:, None] + np.sqrt(2 * np.maximum(var, 0))[:, None] * x[None, :]
    return (expit(f) * w[None, :]).sum(1) / np.sqrt(np.pi)


def _bern_entropy(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def decompose_uncertainty(mu, var, n=64):
    """Probability-scale decomposition for p = sigmoid(f), f ~ N(mu, var) (Gauss-Hermite, n nodes).
    Returns dict: p_mean=E[p], epi_var=Var[p], alea=E[p(1-p)], total=p_mean(1-p_mean),
    H_total=H[p_mean], H_exp=E[H(p)], MI=H_total-H_exp (nats)."""
    x, w = np.polynomial.hermite.hermgauss(n)
    w = w / np.sqrt(np.pi)
    out = dict(p_mean=np.empty_like(mu), epi_var=np.empty_like(mu), alea=np.empty_like(mu),
               H_exp=np.empty_like(mu))
    for s in range(0, len(mu), 20000):
        sl = slice(s, s + 20000)
        f = mu[sl, None] + np.sqrt(2 * np.maximum(var[sl], 0))[:, None] * x[None, :]
        p = expit(f)
        m1 = p @ w; m2 = (p ** 2) @ w
        out['p_mean'][sl] = m1
        out['epi_var'][sl] = np.maximum(m2 - m1 ** 2, 0)
        out['alea'][sl] = m1 - m2
        out['H_exp'][sl] = _bern_entropy(p) @ w
    out['total'] = out['p_mean'] * (1 - out['p_mean'])
    out['H_total'] = _bern_entropy(out['p_mean'])
    out['MI'] = np.maximum(out['H_total'] - out['H_exp'], 0)
    out['epi_sd'] = np.sqrt(out['epi_var'])
    out['latent_mean'] = mu; out['latent_sd'] = np.sqrt(var)
    return out


# ----------------------------------------------------------------------------- model factories
MODEL_ORDER = ['BLR', 'GPC', 'LR-L2', 'RF', 'RF-cal-sig', 'RF-cal-iso']
BAYESIAN = ['BLR', 'GPC']
LR_C_GRID = np.logspace(-3, 3, 13)
RF_GRID = {'clf__min_samples_leaf': [1, 3, 5, 10], 'clf__max_features': ['sqrt', 0.5]}
RF_TREES = 500
GPC_RESTARTS = 4


def gpc_estimator(seed, ard_dim=None):
    ls = 1.0 if ard_dim is None else np.ones(ard_dim)
    kern = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(length_scale=ls, length_scale_bounds=(1e-2, 1e3), nu=2.5)
    return GaussianProcessClassifier(kernel=kern, n_restarts_optimizer=GPC_RESTARTS,
                                     max_iter_predict=200, random_state=seed)


def inner_splits(df_tr, y_tr, seed, grouped=True, n_splits=5):
    """Inner CV splits (on positional indices of the training portion). Spatial: StratifiedGroupKFold
    by block_id (no extra 500 m buffer inside the inner loop); random: StratifiedKFold."""
    if grouped:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y_tr)), y_tr, df_tr['block_id'].values))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y_tr)), y_tr))


@dataclass
class FittedModel:
    name: str
    est: object                # fitted sklearn object (Pipeline / GridSearch best / Calibrated)
    features: list
    info: dict

    def predict(self, df):
        return self.est.predict_proba(df[self.features])[:, 1]

    def pipeline(self):
        return self.est

    def latent(self, df):
        """(mu, var) of the latent function for Bayesian models."""
        pre = self.est.named_steps['prep']; clf = self.est.named_steps['clf']
        Z = pre.transform(df[self.features])
        if isinstance(clf, BayesianLogisticLaplace):
            return clf.latent(Z)
        return gpc_latent(clf, Z)


def fit_model(name, df_tr, features, df_levels, seed, grouped_inner=True, n_jobs_inner=1):
    """Fit one named model on a training dataframe. Returns FittedModel."""
    y = df_tr['label'].values.astype(int)
    X = df_tr[features]
    pre = make_preprocessor(features, df_levels)
    info = {}
    if name == 'BLR':
        est = Pipeline([('prep', pre), ('clf', BayesianLogisticLaplace())]).fit(X, y)
        info['alpha'] = est.named_steps['clf'].alpha_
        info['alpha_at_bound'] = est.named_steps['clf'].alpha_at_bound_
    elif name in ('GPC', 'GPC-ARD'):
        ard = None
        if name == 'GPC-ARD':
            ard = len(pre.fit(X).get_feature_names_out())
        est = Pipeline([('prep', make_preprocessor(features, df_levels)),
                        ('clf', gpc_estimator(seed, ard))]).fit(X, y)
        k = est.named_steps['clf'].kernel_
        info['kernel'] = str(k)
        info['log_marginal_likelihood'] = float(est.named_steps['clf'].log_marginal_likelihood_value_)
    elif name == 'LR-L2':
        sp = inner_splits(df_tr, y, seed, grouped_inner)
        gs = GridSearchCV(Pipeline([('prep', pre), ('clf', LogisticRegression(max_iter=10000))]),
                          {'clf__C': LR_C_GRID}, scoring='neg_brier_score', cv=sp, n_jobs=n_jobs_inner)
        gs.fit(X, y)
        est = gs.best_estimator_
        info['C'] = float(gs.best_params_['clf__C'])
    elif name in ('RF', 'RF-cal-sig', 'RF-cal-iso'):
        sp = inner_splits(df_tr, y, seed, grouped_inner)
        rf = RandomForestClassifier(n_estimators=RF_TREES, random_state=seed, n_jobs=1)
        gs = GridSearchCV(Pipeline([('prep', pre), ('clf', rf)]), RF_GRID,
                          scoring='neg_brier_score', cv=sp, n_jobs=n_jobs_inner)
        gs.fit(X, y)
        info.update({k.replace('clf__', ''): v for k, v in gs.best_params_.items()})
        if name == 'RF':
            est = gs.best_estimator_
        else:
            method = 'sigmoid' if name == 'RF-cal-sig' else 'isotonic'
            base = clone(gs.best_estimator_)
            cal = CalibratedClassifierCV(base, method=method, cv=sp, ensemble=True)
            est = cal.fit(X, y)
            info['calibration'] = method
    else:
        raise ValueError(name)
    return FittedModel(name, est, list(features), info)


def inner_oof(fm: FittedModel, df_tr, df_levels, seed, grouped_inner=True):
    """Inner OOF predictions on the training portion with the outer-fold hyperparameters held fixed
    (used only to choose a training-based Youden threshold)."""
    y = df_tr['label'].values.astype(int)
    sp = inner_splits(df_tr, y, seed + 1, grouped_inner)
    oof = np.full(len(y), np.nan)
    for tr, te in sp:
        sub = df_tr.iloc[tr]
        if fm.name == 'BLR':
            m = Pipeline([('prep', make_preprocessor(fm.features, df_levels)),
                          ('clf', BayesianLogisticLaplace())]).fit(sub[fm.features], y[tr])
        elif fm.name in ('GPC', 'GPC-ARD'):
            m = fit_model(fm.name, sub, fm.features, df_levels, seed).est
        elif fm.name in ('LR-L2', 'RF'):
            m = clone(fm.est).fit(sub[fm.features], y[tr])
        else:  # calibrated RF: same RF params, calibration by 3-fold stratified CV inside inner train
            base = clone(fm.est.estimator)
            m = CalibratedClassifierCV(base, method=fm.info['calibration'],
                                       cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                                       ensemble=True).fit(sub[fm.features], y[tr])
        oof[te] = m.predict_proba(df_tr.iloc[te][fm.features])[:, 1]
    return oof


def youden_threshold(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.argmax(j))
    t = thr[i]
    return float(min(t, 1.0))


# ----------------------------------------------------------------------------- splitting
def spatial_splits(df, fold_col='spatial_fold', excl_col='exclude_from_training_when_testing_fold'):
    """List of (k, train_idx, test_idx) positional indices. Test = fold k; train = other folds minus
    rows whose exclusion list contains k (guarantees >= 500 m train-test separation)."""
    folds = sorted(df[fold_col].unique())
    ex = df[excl_col].astype(str).apply(lambda s: set() if s == 'none' else {int(float(v)) for v in s.split(';')})
    out = []
    for k in folds:
        te = np.where(df[fold_col].values == k)[0]
        tr = np.where((df[fold_col].values != k) & (~ex.apply(lambda s: k in s).values))[0]
        out.append((int(k), tr, te))
    return out


def min_train_test_distance(df, splits):
    xy = df[['x_utm', 'y_utm']].values
    from scipy.spatial import cKDTree
    res = {}
    for k, tr, te in splits:
        d, _ = cKDTree(xy[tr]).query(xy[te])
        res[k] = float(d.min())
    return res


def fold_composition(df, splits):
    rows = []
    for k, tr, te in splits:
        yte = df['label'].values[te]; ytr = df['label'].values[tr]
        other = np.where(df['spatial_fold'].values != k)[0]
        rows.append(dict(fold=k, test_landslides=int(yte.sum()), test_nonlandslides=int((1 - yte).sum()),
                         train_landslides=int(ytr.sum()), train_nonlandslides=int((1 - ytr).sum()),
                         dropped_by_500m_rule=int(len(other) - len(tr)),
                         test_blocks=int(df.iloc[te]['block_id'].nunique()),
                         train_blocks=int(df.iloc[tr]['block_id'].nunique())))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- metrics
def ece(y, p, n_bins=10, strategy='uniform'):
    y = np.asarray(y, float); p = np.asarray(p, float)
    if strategy == 'uniform':
        edges = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    else:  # equal-frequency by rank (ties broken by order -> exactly equal counts)
        r = stats.rankdata(p, method='ordinal') - 1
        idx = np.floor(r * n_bins / len(p)).astype(int)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def _logit_clip(p, eps=1e-3):
    return logit(np.clip(p, eps, 1 - eps))


def calibration_slope_intercept(y, p, eps=1e-3):
    """Logistic recalibration y ~ a + b*logit(p): returns slope b, intercept a of the joint fit, and
    calibration-in-the-large intercept (slope fixed at 1, offset logit p). p clipped to [eps, 1-eps]."""
    y = np.asarray(y, float); z = _logit_clip(np.asarray(p, float), eps)
    X = np.column_stack([np.ones_like(z), z])
    w = np.zeros(2)
    for _ in range(100):
        q = expit(X @ w); g = X.T @ (y - q); H = (X * (q * (1 - q))[:, None]).T @ X + 1e-9 * np.eye(2)
        s = np.linalg.solve(H, g); w += s
        if np.abs(s).max() < 1e-10:
            break
    a0 = 0.0
    for _ in range(100):
        q = expit(a0 + z); g = np.sum(y - q); h = np.sum(q * (1 - q)) + 1e-12
        s = g / h; a0 += s
        if abs(s) < 1e-12:
            break
    return dict(cal_slope=float(w[1]), cal_intercept=float(w[0]), cal_in_the_large=float(a0))


def brier_decomposition(y, p, n_bins=10):
    y = np.asarray(y, float); p = np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ybar = y.mean(); rel = res = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rel += m.mean() * (p[m].mean() - y[m].mean()) ** 2
            res += m.mean() * (y[m].mean() - ybar) ** 2
    unc = ybar * (1 - ybar)
    bs = np.mean((p - y) ** 2)
    return dict(reliability=float(rel), resolution=float(res), uncertainty=float(unc),
                brier=float(bs), decomposition_residual=float(bs - (rel - res + unc)))


def log_loss_clip(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def threshold_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int); yhat = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    mcc = matthews_corrcoef(y, yhat) if len(np.unique(yhat)) > 1 else 0.0
    return dict(accuracy=acc, precision=prec, recall=rec, specificity=spec, f1=f1, mcc=float(mcc),
                fnr=fn / (fn + tp) if fn + tp else np.nan, fpr=fp / (fp + tn) if fp + tn else np.nan,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def binary_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    m = threshold_metrics(y, p, thr)
    m.update(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
             brier=float(np.mean((p - y) ** 2)), log_loss=log_loss_clip(y, p), ece=ece(y, p, 10))
    return m


HEADLINE = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'roc_auc', 'pr_auc',
            'brier', 'log_loss', 'ece', 'fnr', 'fpr']


def fnr_at_specificity(y, p, spec=0.80):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    t = np.quantile(p[y == 0], spec, method='higher')
    yhat = p > t
    return float(np.mean(~yhat[y == 1])), float(t), float(np.mean(~yhat[y == 0]))


# ----------------------------------------------------------------------------- bootstrap / tests
def bootstrap_indices(y, n_boot=2000, seed=MASTER_SEED, groups=None):
    """Stratified (by label) bootstrap, or block bootstrap resampling whole groups if groups given."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    if groups is None:
        i1 = np.where(y == 1)[0]; i0 = np.where(y == 0)[0]
        return [np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]) for _ in range(n_boot)]
    groups = np.asarray(groups); ug = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ug}
    out = []
    while len(out) < n_boot:
        gs = rng.choice(ug, len(ug))
        idx = np.concatenate([members[g] for g in gs])
        if 0 < y[idx].sum() < len(idx):
            out.append(idx)
    return out


def metric_fn_table():
    return {
        'roc_auc': lambda y, p: roc_auc_score(y, p),
        'pr_auc': lambda y, p: average_precision_score(y, p),
        'brier': lambda y, p: float(np.mean((p - y) ** 2)),
        'log_loss': lambda y, p: log_loss_clip(y, p),
        'ece': lambda y, p: ece(y, p, 10),
    }


def bootstrap_metric_samples(y, p, idx_list, thr=0.5, metrics=None):
    """Return DataFrame (n_boot x metrics) of metrics recomputed on each bootstrap resample."""
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    rows = []
    for idx in idx_list:
        yy, pp = y[idx], p[idx]
        m = threshold_metrics(yy, pp, thr)
        r = {k: m[k] for k in ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'fnr', 'fpr']}
        for k, f in metric_fn_table().items():
            r[k] = f(yy, pp)
        if metrics is not None:
            r = {k: r[k] for k in metrics}
        rows.append(r)
    return pd.DataFrame(rows)


def ci(a, level=0.95):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    lo, hi = np.quantile(a, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def _compute_midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def delong_test(y, p1, p2):
    """DeLong et al. (1988) test for two correlated ROC AUCs (fast midrank version, Sun & Xu 2014)."""
    y = np.asarray(y).astype(int)
    pos = y == 1; m = pos.sum(); n = (~pos).sum()
    aucs, v10s, v01s = [], [], []
    for p in (p1, p2):
        p = np.asarray(p, float)
        X, Y = p[pos], p[~pos]
        tx, ty, tz = _compute_midrank(X), _compute_midrank(Y), _compute_midrank(np.concatenate([X, Y]))
        auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        v01s.append((tz[:m] - tx) / n)          # per-positive structural components
        v10s.append(1.0 - (tz[m:] - ty) / m)    # per-negative
        aucs.append(auc)
    v01 = np.vstack(v01s); v10 = np.vstack(v10s)
    S = np.cov(v01) / m + np.cov(v10) / n
    d = aucs[0] - aucs[1]
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = d / np.sqrt(var) if var > 0 else 0.0
    pval = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(var)
    return dict(auc1=float(aucs[0]), auc2=float(aucs[1]), diff=float(d), se=float(se), z=float(z),
                p=float(pval), ci_lo=float(d - 1.96 * se), ci_hi=float(d + 1.96 * se))


def mcnemar_exact(err1, err2):
    """Exact (binomial) McNemar on paired boolean error indicators."""
    err1 = np.asarray(err1, bool); err2 = np.asarray(err2, bool)
    b = int(np.sum(err1 & ~err2)); c = int(np.sum(~err1 & err2))
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return dict(only_model1_wrong=b, only_model2_wrong=c, p=float(p))


def holm(pvals):
    p = np.asarray(pvals, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (n - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def friedman_nemenyi(score_matrix: pd.DataFrame, higher_is_better=True, alpha=0.05):
    """score_matrix: rows = folds (blocks), columns = models. Returns Friedman stat/p, mean ranks, CD."""
    M = score_matrix.values
    chi, p = stats.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
    R = stats.rankdata(-M if higher_is_better else M, axis=1)
    mr = pd.Series(R.mean(0), index=score_matrix.columns)
    k = M.shape[1]; N = M.shape[0]
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    return dict(chi2=float(chi), p=float(p), mean_ranks=mr.to_dict(), cd=float(cd), q_alpha=float(q), n_blocks=N, k=k)


# ----------------------------------------------------------------------------- CV drivers
def _fit_fold(name, df, features, k, tr, te, seed, grouped_inner, youden, keep_model):
    dtr = df.iloc[tr]; dte = df.iloc[te]
    fm = fit_model(name, dtr, features, df, seed + 1000 * k, grouped_inner)
    p = fm.predict(dte)
    res = dict(name=name, fold=k, te=te, p=p, info=fm.info)
    if name in BAYESIAN:
        mu, var = fm.latent(dte)
        res['mu'] = mu; res['var'] = var
    if youden:
        po = inner_oof(fm, dtr, df, seed + 1000 * k, grouped_inner)
        res['youden_thr'] = youden_threshold(dtr['label'].values, po)
    if keep_model:
        res['model'] = fm
    return res


def run_spatial_cv(df, features, models=('BLR', 'GPC', 'LR-L2', 'RF', 'RF-cal-sig', 'RF-cal-iso'),
                   seed=MASTER_SEED, n_jobs=8, youden=True, keep_models=False, splits=None, verbose=0):
    """Spatial block CV over df['spatial_fold'] honouring the 500 m exclusion column.
    Returns dict with
      oof      : DataFrame(point_id,label,spatial_fold,block_id, p_<model>, [mu_/var_ Bayesian],
                           [youden_thr_<model>])
      metrics  : DataFrame (models x HEADLINE metrics) on pooled OOF at threshold 0.5
      fold_metrics : long DataFrame per fold & model
      info     : per fold/model hyperparameters
      models   : {(model, fold): FittedModel} if keep_models
    df must already be passed through prepare_df()."""
    df = df.reset_index(drop=True)
    splits = splits or spatial_splits(df)
    jobs = [(m, k, tr, te) for m in models for (k, tr, te) in splits]
    res = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_fit_fold)(m, df, features, k, tr, te, seed, True, youden, keep_models) for m, k, tr, te in jobs)
    keep = [c for c in ['point_id', 'label', 'spatial_fold', 'block_id', 'x_utm', 'y_utm'] if c in df]
    oof = df[keep].copy()
    info, fold_rows, fitted = [], [], {}
    for r in res:
        m = r['name']
        for col, key in [('p_', 'p'), ('mu_', 'mu'), ('var_', 'var')]:
            if key in r:
                if col + m not in oof:
                    oof[col + m] = np.nan
                oof.loc[r['te'], col + m] = r[key]
        if 'youden_thr' in r:
            if 'youden_thr_' + m not in oof:
                oof['youden_thr_' + m] = np.nan
            oof.loc[r['te'], 'youden_thr_' + m] = r['youden_thr']
        info.append(dict(model=m, fold=r['fold'], **{k: (v if np.isscalar(v) else str(v)) for k, v in r['info'].items()},
                         youden_thr=r.get('youden_thr', np.nan)))
        yte = df['label'].values[r['te']]
        fm_ = binary_metrics(yte, r['p'])
        fold_rows.append(dict(model=m, fold=r['fold'], n=len(yte), **fm_))
        if keep_models:
            fitted[(m, r['fold'])] = r['model']
    metrics = pd.DataFrame({m: binary_metrics(oof['label'].values, oof['p_' + m].values) for m in models}).T
    out = dict(oof=oof, metrics=metrics, fold_metrics=pd.DataFrame(fold_rows), info=pd.DataFrame(info),
               splits=splits)
    if keep_models:
        out['models'] = fitted
    return out


def _fit_random(name, df, features, rep, k, tr, te, seed, cache_dir=None):
    if cache_dir:
        fn = os.path.join(cache_dir, f'{name}_r{rep}_k{k}.npy')
        if os.path.exists(fn):
            return dict(name=name, rep=rep, fold=k, te=te, p=np.load(fn))
    dtr = df.iloc[tr]; dte = df.iloc[te]
    fm = fit_model(name, dtr, features, df, seed + 100 * rep + k, grouped_inner=False)
    p = fm.predict(dte)
    if cache_dir:
        np.save(fn, p)
    return dict(name=name, rep=rep, fold=k, te=te, p=p)


def run_random_cv(df, features, models=('BLR', 'GPC', 'LR-L2', 'RF', 'RF-cal-sig', 'RF-cal-iso'),
                  n_splits=5, n_repeats=10, seed=MASTER_SEED, n_jobs=8, verbose=0, cache_dir=None):
    """Repeated stratified random k-fold CV (non-spatial; inner tuning folds also random).
    cache_dir: optional folder; each (model, repeat, fold) prediction is cached there so an interrupted
    run resumes. Returns dict: fold_metrics (long), pooled_metrics (per repeat pooled OOF), oof (long)."""
    df = df.reset_index(drop=True)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    y = df['label'].values
    jobs = []
    for rep in range(n_repeats):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y)):
            for m in models:
                jobs.append((m, rep, k, tr, te))
    res = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_fit_random)(m, df, features, rep, k, tr, te, seed, cache_dir) for m, rep, k, tr, te in jobs)
    fold_rows, oof_rows = [], []
    P = {}
    for r in res:
        yte = y[r['te']]
        fold_rows.append(dict(model=r['name'], rep=r['rep'], fold=r['fold'], **binary_metrics(yte, r['p'])))
        P.setdefault((r['name'], r['rep']), np.full(len(y), np.nan))[r['te']] = r['p']
    pooled = []
    for (m, rep), p in P.items():
        pooled.append(dict(model=m, rep=rep, **binary_metrics(y, p)))
        oof_rows.append(pd.DataFrame(dict(model=m, rep=rep, idx=np.arange(len(y)), label=y, p=p)))
    return dict(fold_metrics=pd.DataFrame(fold_rows), pooled_metrics=pd.DataFrame(pooled),
                oof=pd.concat(oof_rows, ignore_index=True))


# ----------------------------------------------------------------------------- final fit + map
def fit_final_and_map(df, features, grid, models=('GPC', 'BLR'), seed=MASTER_SEED, n_gh=64):
    """Refit each Bayesian model on all rows of df; predict every grid cell.
    Returns {model: dict(model=FittedModel, arrays=dict(latent_mean, latent_sd, p_mean, epi_sd, epi_var,
    alea, total, H_total, H_exp, MI), p_sklearn=(GPC only) predict_proba)}.
    df and grid must already be passed through prepare_df()."""
    out = {}
    for m in models:
        fm = fit_model(m, df, features, df, seed)
        mu, var = fm.latent(grid)
        arr = decompose_uncertainty(mu, var, n_gh)
        o = dict(model=fm, arrays=arr, p_model=fm.predict(grid))
        out[m] = o
    return out


# ----------------------------------------------------------------------------- classes / SCAI
def fisher_jenks_breaks(values, k, n_bins=1000):
    """Fisher-Jenks optimal k-class breaks, computed exactly on values binned into n_bins equal-width
    bins (bin centres weighted by counts) -- needed because exact Jenks on 94k values is O(k n^2).
    Returns interior break values (k-1), placed at the upper edge of the last bin of each class."""
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    lo, hi = v.min(), v.max()
    edges = np.linspace(lo, hi, n_bins + 1)
    cnt, _ = np.histogram(v, edges)
    # use bin means as representative values
    sums, _ = np.histogram(v, edges, weights=v)
    sq, _ = np.histogram(v, edges, weights=v * v)
    keep = cnt > 0
    w = cnt[keep].astype(float); s1 = sums[keep]; s2 = sq[keep]; upper = edges[1:][keep]
    n = len(w)
    W = np.concatenate([[0], np.cumsum(w)]); S = np.concatenate([[0], np.cumsum(s1)]); Q = np.concatenate([[0], np.cumsum(s2)])

    def ssd(i, j):  # cost of class covering bins i..j-1 (vectorised over i)
        ww = W[j] - W[i]; ss = S[j] - S[i]; qq = Q[j] - Q[i]
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(ww > 0, qq - ss * ss / ww, np.inf)

    cost = np.full((k + 1, n + 1), np.inf); arg = np.zeros((k + 1, n + 1), int)
    cost[0, 0] = 0.0
    for c in range(1, k + 1):
        for j in range(c, n + 1):
            i = np.arange(c - 1, j)
            tot = cost[c - 1, i] + ssd(i, j)
            b = int(np.argmin(tot)); cost[c, j] = tot[b]; arg[c, j] = i[b]
    cuts = []; j = n
    for c in range(k, 0, -1):
        i = arg[c, j]; cuts.append(i); j = i
    cuts = sorted(cuts)[1:]
    return [float(upper[c - 1]) for c in cuts]


def quantile_breaks(values, k):
    return [float(q) for q in np.quantile(values, np.linspace(0, 1, k + 1)[1:-1])]


def classify(values, breaks):
    """Class index 0..len(breaks): value <= breaks[0] -> 0 ... (right-closed upper edges)."""
    return np.searchsorted(np.asarray(breaks), np.asarray(values), side='left')


def scai_table(p_grid, p_landslides, breaks, labels=None, cell_area_km2=0.0009):
    k = len(breaks) + 1
    labels = labels or [f'C{i + 1}' for i in range(k)]
    cg = classify(p_grid, breaks); cl = classify(p_landslides, breaks)
    rows = []
    for i in range(k):
        a = np.mean(cg == i) * 100; nl = int(np.sum(cl == i)); lp = nl / len(cl) * 100
        rows.append(dict(cls=labels[i], lower=(breaks[i - 1] if i > 0 else float(np.min(p_grid))),
                         upper=(breaks[i] if i < k - 1 else float(np.max(p_grid))),
                         cells=int(np.sum(cg == i)), area_km2=float(np.sum(cg == i) * cell_area_km2),
                         area_pct=float(a), landslides=nl, landslide_pct=float(lp),
                         scai=(float(a / lp) if lp > 0 else np.inf),
                         density_ratio=(float(lp / a) if a > 0 else np.nan)))
    return pd.DataFrame(rows)


def cohen_kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


# ----------------------------------------------------------------------------- grouped permutation
def grouped_permutation_importance(fold_models: dict, df, model_name, factor_cols: dict, splits,
                                   n_repeats=30, seed=MASTER_SEED):
    """Spatial-CV grouped permutation importance. For each factor (all of its input columns permuted
    jointly, rows shuffled within each test fold), recompute pooled OOF AUC and Brier.
    Returns long DataFrame (factor, repeat, auc, brier, d_auc, d_brier)."""
    df = df.reset_index(drop=True)
    y = df['label'].values
    base = np.full(len(df), np.nan)
    for k, tr, te in splits:
        base[te] = fold_models[(model_name, k)].predict(df.iloc[te])
    auc0 = roc_auc_score(y, base); br0 = np.mean((base - y) ** 2)
    rng = np.random.default_rng(seed)
    rows = []
    for fac, cols in factor_cols.items():
        for r in range(n_repeats):
            pp = np.full(len(df), np.nan)
            for k, tr, te in splits:
                d = df.iloc[te].copy()
                perm = rng.permutation(len(te))
                d[cols] = d[cols].values[perm]
                pp[te] = fold_models[(model_name, k)].predict(d)
            a = roc_auc_score(y, pp); b = np.mean((pp - y) ** 2)
            rows.append(dict(model=model_name, factor=fac, repeat=r, auc=a, brier=b,
                             d_auc=auc0 - a, d_brier=b - br0))
    return pd.DataFrame(rows), dict(auc=auc0, brier=br0)


def factor_columns(features):
    """Map conditioning factor -> raw input columns (aspect sin+cos jointly)."""
    out = {}
    for f in features:
        out.setdefault(FACTOR_OF.get(f, f), []).append(f)
    return out


def versions():
    import sys, sklearn, scipy, matplotlib, joblib
    v = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
             scikit_learn=sklearn.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
             joblib=joblib.__version__)
    for mod in ['shap', 'rasterio', 'geopandas', 'pyproj']:
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    return v
