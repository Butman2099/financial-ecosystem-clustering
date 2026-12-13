"""
fe_clustering.py
================
Choice of the number of clusters (Kneedle elbow, silhouette, Davies-Bouldin,
Calinski-Harabasz, bootstrap stability) and helpers for the K-Means, Ward,
Gaussian mixture and DBSCAN estimations used in fe_scenarios.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

import fe_config as cfg


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def kneedle(x, y, curve: str = "convex_decreasing"):
    """Kneedle knee/elbow detection (Satopaa et al., 2011).

    Both axes are rescaled to [0, 1]; the knee is the point of maximum
    distance between the curve and the chord joining its end points.
    Returns (knee_x, difference_curve)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    if curve == "convex_decreasing":      # e.g. WCSS versus k
        diff = (1.0 - xn) - yn
    elif curve == "convex_increasing":    # e.g. sorted k-distance graph
        diff = xn - yn
    else:
        raise ValueError(curve)
    return x[int(np.argmax(diff))], diff


def internal_indices(X: np.ndarray, labels: np.ndarray) -> dict:
    """Silhouette, Davies-Bouldin and Calinski-Harabasz (noise label -1 is
    excluded, as is customary for DBSCAN)."""
    mask = labels >= 0
    lab = labels[mask]
    if len(np.unique(lab)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan,
                "calinski_harabasz": np.nan}
    return {"silhouette": silhouette_score(X[mask], lab),
            "davies_bouldin": davies_bouldin_score(X[mask], lab),
            "calinski_harabasz": calinski_harabasz_score(X[mask], lab)}


def bootstrap_stability(X: np.ndarray, k: int, ref_labels: np.ndarray,
                        n_boot: int = cfg.N_BOOTSTRAP,
                        seed: int = cfg.RANDOM_STATE) -> np.ndarray:
    """Bootstrap stability of a K-Means partition (cf. Lange et al., 2004;
    Hennig, 2007): K-Means is re-estimated on each bootstrap resample, every
    original observation is assigned to the nearest re-estimated centroid and
    agreement with the reference partition is measured by the ARI."""
    rng = np.random.default_rng(seed + 1000 * k)
    n = X.shape[0]
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        km = KMeans(n_clusters=k, n_init=10, random_state=seed + b).fit(X[idx])
        out[b] = adjusted_rand_score(ref_labels, km.predict(X))
    return out


def relabel(labels: np.ndarray, order_key: np.ndarray) -> np.ndarray:
    """Renumber clusters 0..k-1 by descending ``order_key`` (one value per
    observation, averaged within clusters).  Noise (-1) is kept."""
    labels = np.asarray(labels)
    uniq = [c for c in np.unique(labels) if c >= 0]
    means = {c: order_key[labels == c].mean() for c in uniq}
    ranking = sorted(uniq, key=lambda c: -means[c])
    mapping = {old: new for new, old in enumerate(ranking)}
    mapping[-1] = -1
    return np.array([mapping[c] for c in labels])


def align_to_reference(labels: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Permute cluster numbers of ``labels`` to best match ``ref``
    (Hungarian algorithm on the contingency table).  Extra clusters, if any,
    receive the next free numbers; noise (-1) is preserved."""
    labels = np.asarray(labels)
    a = [c for c in np.unique(labels) if c >= 0]
    b = [c for c in np.unique(ref) if c >= 0]
    cont = np.array([[np.sum((labels == i) & (ref == j)) for j in b] for i in a])
    rows, cols = linear_sum_assignment(-cont)
    mapping = {a[r]: b[c] for r, c in zip(rows, cols)}
    nxt = max(b) + 1
    for i in a:
        if i not in mapping:
            mapping[i] = nxt
            nxt += 1
    mapping[-1] = -1
    return np.array([mapping[c] for c in labels])


def cramers_v(table: pd.DataFrame) -> tuple[float, float, float]:
    """Chi-square test of independence and bias-corrected Cramer's V
    (Bergsma, 2013) for a contingency table.  Returns (chi2, p, V)."""
    chi2, p, _, _ = stats.chi2_contingency(table.to_numpy())
    n = table.to_numpy().sum()
    r, c = table.shape
    phi2 = chi2 / n
    phi2c = max(0.0, phi2 - (c - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    cc = c - (c - 1) ** 2 / (n - 1)
    v = np.sqrt(phi2c / max(1e-12, min(rc - 1, cc - 1)))
    return float(chi2), float(p), float(v)


# --------------------------------------------------------------------------- #
# Choice of k
# --------------------------------------------------------------------------- #
@dataclass
class KSelection:
    table: pd.DataFrame                # one row per k with all criteria
    k_star: int
    knee_raw: int                      # unconstrained Kneedle elbow
    wcss_curve: pd.DataFrame           # k = 1..10
    stability_draws: dict              # k -> bootstrap ARIs
    rationale: str = ""


def evaluate_k(X: np.ndarray, seed: int = cfg.RANDOM_STATE,
               n_boot: int = cfg.N_BOOTSTRAP) -> KSelection:
    """Compute every model-selection criterion for k in cfg.K_RANGE and apply
    the decision rule.

    Decision rule (elbow-anchored, stability-validated)
    ---------------------------------------------------
    1. The elbow of the K-Means WCSS curve (k = 1..10) is located with Kneedle;
       its normalised distance-to-chord D(k) measures how pronounced the
       elbow is at every k.
    2. A solution is *admissible* if (i) its mean bootstrap ARI is >= 0.80
       ("good" recovery, Steinley 2004), (ii) its average silhouette exceeds
       0.25 (a substantial structure, Kaufman & Rousseeuw 1990) and (iii)
       its smallest cluster holds >= 2 % of the institutions.
    3. k* is the admissible solution with the most pronounced elbow, i.e.
       arg max D(k) over admissible k.  Silhouette, Davies-Bouldin and
       Calinski-Harabasz indices (for K-Means and Ward) and the BIC of
       full-covariance Gaussian mixtures are reported as corroborating
       evidence.
    """
    n = X.shape[0]
    wcss = []
    for k in cfg.ELBOW_K_RANGE:
        wcss.append(KMeans(n_clusters=k, n_init=cfg.N_INIT_KMEANS,
                           random_state=seed).fit(X).inertia_)
    knee_k, diff = kneedle(cfg.ELBOW_K_RANGE, wcss)
    wcss_df = pd.DataFrame({"k": cfg.ELBOW_K_RANGE, "WCSS": wcss,
                            "Kneedle_D": diff})

    rows, draws = [], {}
    for k in cfg.K_RANGE:
        km = KMeans(n_clusters=k, n_init=cfg.N_INIT_KMEANS,
                    random_state=seed).fit(X)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        gmm = GaussianMixture(n_components=k, covariance_type="full",
                              n_init=cfg.N_INIT_GMM, reg_covar=cfg.GMM_REG_COVAR,
                              random_state=seed).fit(X)
        stab = bootstrap_stability(X, k, km.labels_, n_boot=n_boot, seed=seed)
        draws[k] = stab
        ik = internal_indices(X, km.labels_)
        iw = internal_indices(X, ward)
        rows.append({
            "k": k,
            "WCSS": km.inertia_,
            "Kneedle_D": float(diff[cfg.ELBOW_K_RANGE.index(k)]),
            "Silhouette_KM": ik["silhouette"],
            "DaviesBouldin_KM": ik["davies_bouldin"],
            "CalinskiHarabasz_KM": ik["calinski_harabasz"],
            "Silhouette_Ward": iw["silhouette"],
            "DaviesBouldin_Ward": iw["davies_bouldin"],
            "CalinskiHarabasz_Ward": iw["calinski_harabasz"],
            "BIC_GMM": gmm.bic(X),
            "Stability_ARI_mean": stab.mean(),
            "Stability_ARI_sd": stab.std(ddof=1),
            "Min_cluster_share": np.bincount(km.labels_).min() / n,
            "ARI_KM_vs_Ward": adjusted_rand_score(km.labels_, ward),
        })
    tab = pd.DataFrame(rows)
    tab["Admissible"] = ((tab["Stability_ARI_mean"] >= cfg.STABILITY_MIN)
                         & (tab["Silhouette_KM"] > cfg.SILHOUETTE_MIN)
                         & (tab["Min_cluster_share"] >= cfg.MIN_CLUSTER_SHARE))
    adm = tab[tab["Admissible"]]
    if adm.empty:                                   # fall back: most stable k
        k_star = int(tab.loc[tab["Stability_ARI_mean"].idxmax(), "k"])
        why = "no admissible k; the most stable solution was retained"
    else:
        k_star = int(adm.loc[adm["Kneedle_D"].idxmax(), "k"])
        why = ("Kneedle elbow" if k_star == knee_k else
               f"most pronounced elbow among admissible k (raw elbow k={int(knee_k)} "
               "failed the admissibility screen)")
    tab["Selected"] = tab["k"] == k_star
    # optima of each index, for reporting
    optima = {
        "Silhouette_KM": int(tab.loc[tab["Silhouette_KM"].idxmax(), "k"]),
        "DaviesBouldin_KM": int(tab.loc[tab["DaviesBouldin_KM"].idxmin(), "k"]),
        "CalinskiHarabasz_KM": int(tab.loc[tab["CalinskiHarabasz_KM"].idxmax(), "k"]),
        "Silhouette_Ward": int(tab.loc[tab["Silhouette_Ward"].idxmax(), "k"]),
        "DaviesBouldin_Ward": int(tab.loc[tab["DaviesBouldin_Ward"].idxmin(), "k"]),
        "BIC_GMM": int(tab.loc[tab["BIC_GMM"].idxmin(), "k"]),
        "Stability": int(tab.loc[tab["Stability_ARI_mean"].idxmax(), "k"]),
    }
    tab.attrs["optima"] = optima
    return KSelection(tab, k_star, int(knee_k), wcss_df, draws, why)


# --------------------------------------------------------------------------- #
# Algorithms
# --------------------------------------------------------------------------- #
def gmm_model_selection(X: np.ndarray, seed: int = cfg.RANDOM_STATE):
    """BIC over k = 1..10 and the four covariance structures."""
    rows = []
    for cov in ["full", "tied", "diag", "spherical"]:
        for k in cfg.ELBOW_K_RANGE:
            g = GaussianMixture(n_components=k, covariance_type=cov,
                                n_init=cfg.N_INIT_GMM, reg_covar=cfg.GMM_REG_COVAR,
                                random_state=seed).fit(X)
            rows.append({"covariance": cov, "k": k, "BIC": g.bic(X),
                         "AIC": g.aic(X)})
    return pd.DataFrame(rows)


def dbscan_parameters(X: np.ndarray):
    """MinPts = 2 x dimensionality (Sander et al., 1998; Schubert et al.,
    2017); eps = knee of the sorted MinPts-distance graph (Kneedle)."""
    min_samples = max(4, 2 * X.shape[1])
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    dist, _ = nn.kneighbors(X)
    kdist = np.sort(dist[:, -1])
    idx = np.arange(len(kdist))
    knee_idx, _ = kneedle(idx, kdist, curve="convex_increasing")
    eps = float(kdist[int(knee_idx)])
    return min_samples, eps, kdist
