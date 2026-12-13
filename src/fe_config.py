"""
fe_config.py
============
Central configuration for the cluster analysis of the Ukrainian financial
ecosystem: file paths, random seed, scenario definitions, model-selection
thresholds and the publication style (fonts, palette, figure sizes).

Every tunable choice of the pipeline lives here so that the analysis can be
reproduced, audited and varied from a single place.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DATA_FILE = PROJECT_DIR / "data" / "Participants_of_financial_ecosystem.csv"
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE = 2026          # single master seed for every stochastic step
N_INIT_KMEANS = 50           # k-means++ restarts for the reference solutions
N_INIT_GMM = 10              # EM restarts for Gaussian mixtures
GMM_REG_COVAR = 1e-3         # covariance floor (avoids degenerate components
                             # caused by tied values, e.g. exact-zero results)
N_BOOTSTRAP = 500           # bootstrap replicates for cluster stability

# --------------------------------------------------------------------------- #
# Variables and scenarios
# --------------------------------------------------------------------------- #
RAW_VARS = ["assets", "capital", "fin_result", "roa", "roe"]
FEATURES = ["Assets", "Capital", "FinResult", "ROA", "ROE"]

VAR_LABELS = {                        # axis / table labels (English)
    "Assets": "Assets",
    "Capital": "Capital",
    "FinResult": "Financial result",
    "ROA": "ROA",
    "ROE": "ROE",
}
RAW_UNITS = {
    "assets": "UAH thousand", "capital": "UAH thousand",
    "fin_result": "UAH thousand", "roa": "%", "roe": "%",
}
FEATURE_TO_RAW = dict(zip(FEATURES, RAW_VARS))

# The clustering scenarios are defined in fe_scenarios.SCENARIOS.

# Institution types. The first block of the source file carries no section
# header; its members are insurance companies (names contain "СК"/"страх...").
SECTOR_MAP_UA = {
    "Страхові компанії": "Insurance companies",
    "Кредитні спілки": "Credit unions",
    "Ломбарди": "Pawnshops",
    "Фінансові компанії": "Financial companies",
    "Банки": "Banks",
}
SECTOR_ORDER = ["Banks", "Insurance companies", "Financial companies",
                "Credit unions", "Pawnshops"]
SECTOR_CODE = {"Banks": "BNK", "Insurance companies": "INS",
               "Financial companies": "FIN", "Credit unions": "CRU",
               "Pawnshops": "PWN"}

# --------------------------------------------------------------------------- #
# Choice of the number of clusters
# --------------------------------------------------------------------------- #
K_RANGE = list(range(2, 11))          # candidate k for all partitioning methods
ELBOW_K_RANGE = list(range(1, 11))    # WCSS curve starts at k = 1 (total SS)
STABILITY_MIN = 0.80    # mean bootstrap ARI; "good" recovery (Steinley, 2004)
SILHOUETTE_MIN = 0.25   # below 0.25 "no substantial structure" (Kaufman &
                        # Rousseeuw, 1990)
MIN_CLUSTER_SHARE = 0.02  # every cluster must hold >= 2 % of the sample

# --------------------------------------------------------------------------- #
# Outlier treatment / transformations
# --------------------------------------------------------------------------- #
WINSOR_LIMITS = (0.01, 0.99)          # used only in the robustness variant
MAD_Z_CUTOFF = 3.5                    # Iglewicz & Hoaglin (1993)
MCD_ALPHA = 0.975                     # chi-square quantile for robust distances


# --------------------------------------------------------------------------- #
# Publication style
# --------------------------------------------------------------------------- #
FIG_FORMATS = ("png", "pdf")          # add "tiff" or "eps" if a journal asks
FIG_DPI = 600                         # raster resolution for PNG/TIFF
DOC_DPI = 300                         # lighter copies embedded in the DOCX
FIG_WIDTH_DOUBLE = 7.2                # inches (183 mm, double column)
FIG_WIDTH_SINGLE = 3.5                # inches (89 mm, single column)

FONT_FAMILY = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
BASE_FONT_SIZE = 8

# Okabe-Ito colour-blind-safe palette (Okabe & Ito, 2008; Wong, 2011).  The
# first four slots were verified to pass all-pairs CVD separation.  Slots 5-6
# are used only with secondary (marker) encoding.
CLUSTER_COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00",
                  "#CC79A7", "#56B4E9", "#000000"]
NOISE_COLOR = "#9A9A9A"
SECTOR_MARKERS = {"Banks": "s", "Insurance companies": "^",
                  "Financial companies": "o", "Credit unions": "D",
                  "Pawnshops": "v"}
DIVERGING_CMAP = "RdBu_r"             # ColorBrewer diverging, neutral midpoint
SEQUENTIAL_CMAP = "Blues"
