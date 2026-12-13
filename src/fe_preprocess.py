"""
fe_preprocess.py
================
Outlier diagnostics, variance-stabilising transformations and feature scaling.

Rationale
---------
The five indicators live on radically different scales: balance-sheet
aggregates span more than six orders of magnitude (from ~UAH 0.1 million for
the smallest credit union to ~UAH 941 billion for the largest bank), the
financial result changes sign, and the profitability ratios have long tails
(ROE ranges from about -209 % to +949 %).  Euclidean-distance and
Gaussian-likelihood clustering are dominated by such extreme values, while in
a financial ecosystem the most extreme observations are frequently the
systemically important institutions themselves.  The pipeline therefore
*treats* outliers by transformation instead of deleting them:

* strictly positive stocks (Assets, Capital)  -> log10(x);
* the signed flow (Financial result)          -> inverse hyperbolic sine
  asinh(x / theta) with theta estimated by maximum likelihood (Burbidge,
  Magee & Robb, 1988); the IHS behaves like a signed logarithm for
  |x| >> theta and is linear around zero, so profits and losses of similar
  magnitude remain comparable;
* scale-free ratios (ROA, ROE)                 -> asinh(x / s) with s the
  robust standard deviation (IQR / 1.349): linear, i.e. measured in
  percentage points, for typical institutions and logarithmically compressed
  in the tails (a smooth, rank-preserving alternative to winsorisation);
* all transformed features                    -> z-standardisation
  (StandardScaler), so that every indicator carries equal weight.

Alternative treatments (winsorisation, Yeo-Johnson power transformation,
robust scaling) are implemented for the robustness analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler

import fe_config as cfg


# --------------------------------------------------------------------------- #
# Elementary transformations
# --------------------------------------------------------------------------- #
def ihs(x, theta: float):
    """Inverse hyperbolic sine transformation asinh(x / theta)."""
    return np.arcsinh(np.asarray(x, dtype=float) / theta)


def ihs_inverse(y, theta: float):
    """Back-transformation of :func:`ihs` (used to label plot axes)."""
    return theta * np.sinh(np.asarray(y, dtype=float))


def ihs_theta_mle(x) -> float:
    """Maximum-likelihood scale of the IHS transformation.

    Burbidge et al. (1988) write the transformation as g(x) = asinh(l*x)/l and
    choose l by maximising the Gaussian profile log-likelihood of g(x),
    including the Jacobian term sum(log g'(x)) = -0.5 * sum(log(1 + l^2 x^2)).
    The returned value is theta = 1 / l, in the units of ``x``.
    """
    x = np.asarray(x, dtype=float)
    n = x.size

    def neg_loglik(log_l):
        lam = np.exp(log_l)
        y = np.arcsinh(lam * x) / lam
        return 0.5 * n * np.log(y.var()) + 0.5 * np.sum(np.log1p((lam * x) ** 2))

    res = optimize.minimize_scalar(neg_loglik, bounds=(-25.0, 10.0),
                                   method="bounded")
    return float(1.0 / np.exp(res.x))


def robust_sd(x) -> float:
    """Normal-consistent robust standard deviation, IQR / 1.349."""
    q1, q3 = np.percentile(np.asarray(x, dtype=float), [25, 75])
    return float((q3 - q1) / 1.349)


# --------------------------------------------------------------------------- #
# Feature construction
# --------------------------------------------------------------------------- #
@dataclass
class FeatureSet:
    """Transformed (unscaled) features plus the parameters that produced them."""
    spec: str
    transformed: pd.DataFrame          # columns = cfg.FEATURES
    params: dict = field(default_factory=dict)
    description: str = ""


def build_features(sample: pd.DataFrame, spec: str = "main") -> FeatureSet:
    """Return the transformed indicators for a given preprocessing ``spec``.

    Specs
    -----
    main         log10 stocks; IHS-MLE financial result; robust-scaled IHS ratios
    winsor       as *main* but ratios winsorised at the 1st/99th percentiles and
                 kept in linear percentage points (conventional finance practice)
    ihs_mle      IHS with ML-estimated scale for all three signed variables
    yeo_johnson  Yeo-Johnson power transformation of the five raw indicators
    """
    t = pd.DataFrame(index=sample.index)
    p: dict = {}
    if spec == "yeo_johnson":
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        vals = pt.fit_transform(sample[cfg.RAW_VARS].to_numpy(float))
        t = pd.DataFrame(vals, columns=cfg.FEATURES, index=sample.index)
        p = {f"lambda_{f}": float(l) for f, l in zip(cfg.FEATURES, pt.lambdas_)}
        return FeatureSet(spec, t, p, "Yeo-Johnson (ML) on all indicators")

    t["Assets"] = np.log10(sample["assets"])
    t["Capital"] = np.log10(sample["capital"])
    theta_fr = ihs_theta_mle(sample["fin_result"])
    t["FinResult"] = ihs(sample["fin_result"], theta_fr)
    p["theta_FinResult"] = theta_fr

    if spec == "main":
        for f, raw in [("ROA", "roa"), ("ROE", "roe")]:
            s = robust_sd(sample[raw])
            t[f] = ihs(sample[raw], s)
            p[f"theta_{f}"] = s
        desc = ("log10 stocks; IHS(FR/theta_MLE); IHS(ratio/robust SD)")
    elif spec == "winsor":
        for f, raw in [("ROA", "roa"), ("ROE", "roe")]:
            lo, hi = np.percentile(sample[raw], [100 * q for q in cfg.WINSOR_LIMITS])
            t[f] = sample[raw].clip(lo, hi)
            p[f"winsor_{f}"] = (float(lo), float(hi))
        desc = "log10 stocks; IHS(FR/theta_MLE); ratios winsorised 1%/99%"
    elif spec == "ihs_mle":
        for f, raw in [("ROA", "roa"), ("ROE", "roe")]:
            th = ihs_theta_mle(sample[raw])
            t[f] = ihs(sample[raw], th)
            p[f"theta_{f}"] = th
        desc = "log10 stocks; IHS with ML scale for FR, ROA and ROE"
    else:
        raise ValueError(f"Unknown preprocessing spec: {spec}")
    return FeatureSet(spec, t[cfg.FEATURES], p, desc)


def scale(features: pd.DataFrame, cols: list[str], scaler: str = "standard"):
    """z-standardise (default) or robust-scale the selected columns.

    Returns the scaled matrix and the fitted scaler (needed to project decision
    boundaries back onto the original feature axes)."""
    sc = StandardScaler() if scaler == "standard" else RobustScaler()
    X = sc.fit_transform(features[cols].to_numpy(float))
    return X, sc


# --------------------------------------------------------------------------- #
# Outlier diagnostics
# --------------------------------------------------------------------------- #
def _tukey_flags(x: np.ndarray, k: float) -> np.ndarray:
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


def _mad_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad == 0:
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


@dataclass
class OutlierReport:
    univariate: pd.DataFrame           # counts per variable and rule
    by_entity: pd.DataFrame            # entity-level scores and flags
    shape: pd.DataFrame                # skewness / kurtosis raw vs transformed


def outlier_diagnostics(sample: pd.DataFrame, feats: FeatureSet,
                        seed: int = cfg.RANDOM_STATE) -> OutlierReport:
    """Univariate (Tukey fences, MAD z-scores) and multivariate (robust
    Mahalanobis distance from the Minimum Covariance Determinant, Isolation
    Forest) outlier diagnostics, on the raw and on the transformed scale."""
    rows, shape_rows = [], []
    for f in cfg.FEATURES:
        raw = sample[cfg.FEATURE_TO_RAW[f]].to_numpy(float)
        tr = feats.transformed[f].to_numpy(float)
        rows.append({
            "Variable": cfg.VAR_LABELS[f],
            "Tukey 1.5xIQR (raw)": int(_tukey_flags(raw, 1.5).sum()),
            "Tukey 3xIQR (raw)": int(_tukey_flags(raw, 3.0).sum()),
            "|MAD z| > 3.5 (raw)": int((np.abs(_mad_z(raw)) > cfg.MAD_Z_CUTOFF).sum()),
            "Tukey 1.5xIQR (transformed)": int(_tukey_flags(tr, 1.5).sum()),
            "Tukey 3xIQR (transformed)": int(_tukey_flags(tr, 3.0).sum()),
            "|MAD z| > 3.5 (transformed)": int((np.abs(_mad_z(tr)) > cfg.MAD_Z_CUTOFF).sum()),
        })
        shape_rows.append({
            "Variable": cfg.VAR_LABELS[f],
            "Skewness (raw)": stats.skew(raw), "Excess kurtosis (raw)": stats.kurtosis(raw),
            "Skewness (transformed)": stats.skew(tr),
            "Excess kurtosis (transformed)": stats.kurtosis(tr),
        })
    uni = pd.DataFrame(rows)
    shape = pd.DataFrame(shape_rows)

    # multivariate, on the standardised transformed 5-D space
    X, _ = scale(feats.transformed, cfg.FEATURES)
    mcd = MinCovDet(random_state=seed).fit(X)
    d2 = mcd.mahalanobis(X)
    cut = stats.chi2.ppf(cfg.MCD_ALPHA, df=X.shape[1])
    iso = IsolationForest(n_estimators=500, contamination="auto",
                          random_state=seed).fit(X)
    by_entity = sample[["entity_id", "sector", "name_en", "assets", "capital",
                        "fin_result", "roa", "roe"]].copy()
    by_entity["robust_mahalanobis_d2"] = d2
    by_entity["mcd_outlier"] = d2 > cut
    by_entity["iforest_score"] = -iso.score_samples(X)   # higher = more anomalous
    by_entity["iforest_outlier"] = iso.predict(X) == -1
    by_entity["both_flags"] = by_entity["mcd_outlier"] & by_entity["iforest_outlier"]
    uni.attrs["mcd_cutoff"] = float(cut)
    return OutlierReport(uni, by_entity, shape)
