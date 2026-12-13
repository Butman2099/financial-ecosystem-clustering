"""
fe_scenarios.py
===============
Clustering scenarios, size index, effective weights and cross-sector
comparability checks.

Design
------
1. The five reported indicators contain only three independent quantities,
   because FR = ROA x A / 100 and ROE = ROA x A / K.  Indicators are organised
   by economic dimension - scale (A, K), profitability (ROA) and capital
   structure (K / A) - and a derived quantity is never used in one distance
   together with its components.
2. S1 (size) uses log assets and log capital.  Profitability and loss
   incidence are external characteristics used to describe and test the tiers.
3. S2 (profitability) uses ROA, the return measure least driven by
   sector-specific leverage; ROE is reported descriptively and decomposed with
   the DuPont identity.
4. S3 (comprehensive) combines a size index and ROA with equal weights.  The
   size index is the first principal component of standardised log assets and
   log capital, i.e. their equally weighted mean, re-standardised.
5. Cross-sector comparability is examined by the share of each indicator's
   variance explained by institution type, by clustering within each type, and
   by pooled clustering of sector-relative (within-type standardised)
   indicators.
6. Alternative specifications ({A, K, FR, ROA, ROE}, {A, K, ROA},
   {size, ROA, K/A} and {ROA, ROE}) are estimated with the same rule for k, and
   the effective weight of every variable is measured by its share of the
   between-cluster sum of squares.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, StandardScaler

import fe_clustering as fc
import fe_config as cfg
import fe_preprocess as fp

SEED = cfg.RANDOM_STATE

# --------------------------------------------------------------------------- #
# Scenarios and alternative specifications
# --------------------------------------------------------------------------- #
SCENARIOS = {
    "S1": {"name": "Size", "features": ["Assets", "Capital"],
           "order": "Assets"},
    "S2": {"name": "Profitability", "features": ["ROA"], "order": "ROA"},
    "S3": {"name": "Comprehensive (balanced)",
           "features": ["SizeIndex", "ROA"], "order": "SizeIndex"},
}

# alternative comprehensive / profitability specifications for comparison
ALT_SPECS = {
    "S3_five": {"label": "Five indicators: A, K, FR, ROA, ROE",
                "features": ["Assets", "Capital", "FinResult", "ROA", "ROE"],
                "order": "Assets"},
    "S3_AKROA": {"label": "Non-redundant: A, K, ROA",
                 "features": ["Assets", "Capital", "ROA"], "order": "Assets"},
    "S3_SizeROAEA": {"label": "Three dimensions: size, ROA, E/A",
                     "features": ["SizeIndex", "ROA", "EA"],
                     "order": "SizeIndex"},
    "S2_ROAROE": {"label": "Two ratios: ROA, ROE",
                  "features": ["ROA", "ROE"], "order": "ROA"},
}

# economic dimension of every clustering variable (for effective weights)
DIMENSION = {"Assets": "Scale", "Capital": "Scale", "SizeIndex": "Scale",
             "FinResult": "Scale x profitability", "ROA": "Profitability",
             "ROE": "Profitability x leverage", "EA": "Capital structure"}

WITHIN_K_RANGE = list(range(2, 7))     # candidate k inside one sector
WITHIN_MIN_SHARE = 0.05                # >= 5 % (about 3 institutions in n = 60)


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def size_index(t: pd.DataFrame) -> np.ndarray:
    """First principal component of standardised log assets and log capital
    (equal loadings for two positively correlated variables), standardised."""
    z = StandardScaler().fit_transform(t[["Assets", "Capital"]].to_numpy(float))
    s = z.mean(axis=1)
    return (s - s.mean()) / s.std(ddof=0)


def transformed_features(sample: pd.DataFrame, spec: str = "main"):
    """Transformed indicators of fe_preprocess.build_features plus
    EA = log10(capital / assets) and the size index."""
    fs = fp.build_features(sample.reset_index(drop=True), spec)
    t = fs.transformed.copy()
    t["EA"] = np.log10(sample["equity_to_assets"].to_numpy(float))
    t["SizeIndex"] = size_index(t)
    return t, fs.params


def sector_relative(t: pd.DataFrame, sector: np.ndarray, cols) -> pd.DataFrame:
    """z-standardise each column within each institution type."""
    out = t.copy()
    for c in cols:
        x = t[c].astype(float)
        out[c] = x.groupby(sector).transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    return out


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def zmat(t: pd.DataFrame, cols, scaler: str = "standard") -> np.ndarray:
    sc = StandardScaler() if scaler == "standard" else RobustScaler()
    return sc.fit_transform(t[cols].to_numpy(float))


def kmeans_partition(X: np.ndarray, k: int, order: np.ndarray, seed: int = SEED):
    """Reference K-Means partition, clusters numbered 0..k-1 by decreasing
    mean of ``order``."""
    km = KMeans(n_clusters=k, n_init=cfg.N_INIT_KMEANS, random_state=seed).fit(X)
    lab = fc.relabel(km.labels_, order)
    return lab


def bss_shares(X: np.ndarray, lab: np.ndarray, cols) -> pd.DataFrame:
    """R^2 of every (standardised) variable on the partition and its share of
    the total between-cluster sum of squares = effective weight in the
    partition."""
    out = {}
    for j, c in enumerate(cols):
        x = X[:, j]
        tot = ((x - x.mean()) ** 2).sum()
        bss = sum(((x[lab == g].mean() - x.mean()) ** 2) * (lab == g).sum()
                  for g in np.unique(lab))
        out[c] = bss / tot
    r2 = pd.Series(out)
    return pd.DataFrame({"R2": r2, "BSS_share": r2 / r2.sum(),
                         "Dimension": [DIMENSION[c] for c in cols]})


def type_association(sector: np.ndarray, lab: np.ndarray) -> dict:
    tab = pd.crosstab(lab, sector)
    chi2, p, v = fc.cramers_v(tab)
    return {"chi2": chi2, "p": p, "V": v,
            "ARI": adjusted_rand_score(sector, lab),
            "AMI": adjusted_mutual_info_score(sector, lab)}


def evaluate_k_within(X: np.ndarray, n_boot: int, seed: int = SEED,
                      ks=WITHIN_K_RANGE, min_share=WITHIN_MIN_SHARE):
    """The decision rule of fc.evaluate_k (Kneedle elbow over k = 1..10,
    admissibility: bootstrap ARI >= 0.80, silhouette > 0.25) for one sector,
    with candidate k = 2..6 and a minimum cluster size of 5 %."""
    n = X.shape[0]
    kmax = min(10, n - 1)
    wcss = [KMeans(n_clusters=k, n_init=cfg.N_INIT_KMEANS,
                   random_state=seed).fit(X).inertia_ for k in range(1, kmax + 1)]
    _, diff = fc.kneedle(list(range(1, kmax + 1)), wcss)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=cfg.N_INIT_KMEANS, random_state=seed).fit(X)
        st = fc.bootstrap_stability(X, k, km.labels_, n_boot=n_boot, seed=seed)
        rows.append({"k": k, "Kneedle_D": float(diff[k - 1]),
                     "Silhouette_KM": silhouette_score(X, km.labels_),
                     "Stability_ARI_mean": st.mean(),
                     "Stability_ARI_sd": st.std(ddof=1),
                     "Min_cluster_share": np.bincount(km.labels_).min() / n})
    tab = pd.DataFrame(rows)
    tab["Admissible"] = ((tab["Stability_ARI_mean"] >= cfg.STABILITY_MIN)
                         & (tab["Silhouette_KM"] > cfg.SILHOUETTE_MIN)
                         & (tab["Min_cluster_share"] >= min_share))
    adm = tab[tab["Admissible"]]
    if adm.empty:
        k_star, admissible = int(tab.loc[tab["Stability_ARI_mean"].idxmax(), "k"]), False
    else:
        k_star, admissible = int(adm.loc[adm["Kneedle_D"].idxmax(), "k"]), True
    tab["Selected"] = tab["k"] == k_star
    return tab, k_star, admissible


# --------------------------------------------------------------------------- #
# One scenario: K-Means reference plus Ward, GMM and DBSCAN
# --------------------------------------------------------------------------- #
def run_scenario(t: pd.DataFrame, cols, order_col, n_boot: int,
                         seed: int = SEED, k_override: int | None = None,
                         with_k_selection: bool = True, with_algorithms: bool = True):
    X = zmat(t, cols)
    res = {"cols": list(cols), "X": X}
    if with_k_selection:
        ksel = fc.evaluate_k(X, seed=seed, n_boot=n_boot)
        res["ksel"] = ksel
        k = k_override or ksel.k_star
    else:
        k = k_override
    res["k"] = k
    okey = X[:, cols.index(order_col)]
    lab = kmeans_partition(X, k, okey, seed)
    res["labels"] = {"K-Means": lab}
    res["centers"] = np.vstack([X[lab == c].mean(axis=0) for c in range(k)])
    res["silhouette"] = silhouette_score(X, lab)
    if not with_algorithms:
        return res
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    res["labels"]["Ward"] = fc.align_to_reference(ward.labels_, lab)
    grid = fc.gmm_model_selection(X, seed)
    at_k = grid[grid["k"] == k].sort_values("BIC").iloc[0]
    gmm = GaussianMixture(n_components=k, covariance_type=at_k["covariance"],
                          n_init=cfg.N_INIT_GMM, reg_covar=cfg.GMM_REG_COVAR,
                          random_state=seed).fit(X)
    res["labels"]["GMM"] = fc.align_to_reference(gmm.predict(X), lab)
    post = gmm.predict_proba(X).max(axis=1)
    best = grid.sort_values("BIC").iloc[0]
    ms, eps, kdist = fc.dbscan_parameters(X)
    db = DBSCAN(eps=eps, min_samples=ms).fit(X).labels_
    if (db >= 0).any():
        db = fc.relabel(db, okey)
    res["labels"]["DBSCAN"] = db
    res["info"] = {"gmm_cov_at_k": at_k["covariance"],
                   "gmm_bic_opt": (int(best["k"]), best["covariance"]),
                   "gmm_share_uncertain": float(np.mean(post < 0.80)),
                   "gmm_max_posterior": post, "gmm_grid": grid,
                   "dbscan_min_samples": ms, "dbscan_eps": eps,
                   "dbscan_kdist": kdist,
                   "dbscan_n_clusters": int(len(set(db)) - (1 if -1 in db else 0)),
                   "dbscan_noise_share": float(np.mean(db == -1))}
    vrows = []
    for alg, l in res["labels"].items():
        ind = fc.internal_indices(X, l)
        vrows.append({"Algorithm": alg, "Clusters": int(len(set(l[l >= 0]))),
                      "Noise share": float(np.mean(l == -1)),
                      "Silhouette": ind["silhouette"],
                      "Davies-Bouldin": ind["davies_bouldin"],
                      "Calinski-Harabasz": ind["calinski_harabasz"],
                      "ARI vs K-Means": adjusted_rand_score(lab, l),
                      "AMI vs K-Means": adjusted_mutual_info_score(lab, l)})
    res["validity"] = pd.DataFrame(vrows)
    if X.shape[1] > 1:
        res["pca_explained"] = PCA().fit(X).explained_variance_ratio_
    return res


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def profile(sample: pd.DataFrame, lab: np.ndarray) -> pd.DataFrame:
    """Economic profile of every cluster (labels 0..k-1)."""
    A, K, FR = (sample[c].to_numpy(float) for c in ("assets", "capital", "fin_result"))
    rows = []
    for c in range(int(lab.max()) + 1):
        m = lab == c
        g = sample[m]
        r = {"cluster": c + 1, "n": int(m.sum()), "pct_N": 100 * m.mean(),
             "assets_share": 100 * A[m].sum() / A.sum(),
             "capital_share": 100 * K[m].sum() / K.sum(),
             "result_share": 100 * FR[m].sum() / FR.sum(),
             "agg_ROA": 100 * FR[m].sum() / A[m].sum(),
             "agg_ROE": 100 * FR[m].sum() / K[m].sum()}
        for raw in ["assets", "capital", "fin_result", "roa", "roe",
                    "equity_to_assets"]:
            q1, med, q3 = np.percentile(g[raw], [25, 50, 75])
            r[f"{raw}_med"], r[f"{raw}_q1"], r[f"{raw}_q3"] = med, q1, q3
        r["loss_n"] = int(g["flag_loss"].sum())
        r["loss_pct"] = 100 * g["flag_loss"].mean()
        r["zero_n"] = int(g["flag_zero_result"].sum())
        for s in cfg.SECTOR_ORDER:
            r[f"n_{cfg.SECTOR_CODE[s]}"] = int((g["sector"] == s).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def external_tests(sample: pd.DataFrame, lab: np.ndarray) -> dict:
    """Tests of characteristics NOT used for clustering: loss incidence (chi2),
    ROA and ROE (Kruskal-Wallis)."""
    ct = pd.crosstab(lab, sample["flag_loss"].to_numpy())
    chi2, p, _, _ = stats.chi2_contingency(ct)
    out = {"loss_chi2": chi2, "loss_p": p}
    for v in ["roa", "roe", "equity_to_assets"]:
        h, pv = stats.kruskal(*[sample.loc[lab == c, v] for c in np.unique(lab)])
        out[f"{v}_KW_H"], out[f"{v}_KW_p"] = h, pv
    return out


def sector_variance_shares(t: pd.DataFrame, sector: np.ndarray, cols) -> pd.DataFrame:
    """eta^2 (between-type share of variance of the transformed indicator) and
    the Kruskal-Wallis epsilon^2."""
    rows = []
    n = len(sector)
    for c in cols:
        x = t[c].to_numpy(float)
        groups = [x[sector == g] for g in cfg.SECTOR_ORDER]
        ssb = sum(len(g) * (g.mean() - x.mean()) ** 2 for g in groups)
        sst = ((x - x.mean()) ** 2).sum()
        h, p = stats.kruskal(*groups)
        rows.append({"variable": c, "eta2": ssb / sst, "KW_H": h, "KW_p": p,
                     "epsilon2": h / (n - 1)})
    return pd.DataFrame(rows)


def dupont(sample: pd.DataFrame, lab: np.ndarray, cluster: int) -> pd.DataFrame:
    """Medians of ROA, equity multiplier A/K and ROE by type inside a cluster."""
    g = sample[lab == cluster].copy()
    g["mult"] = g["assets"] / g["capital"]
    out = g.groupby("sector").agg(n=("roa", "size"), ROA=("roa", "median"),
                                  mult=("mult", "median"), ROE=("roe", "median"),
                                  EA=("equity_to_assets", "median"))
    return out.reindex([s for s in cfg.SECTOR_ORDER if s in out.index])
