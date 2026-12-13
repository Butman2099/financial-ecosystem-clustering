# Machine-learning clustering of banks and non-bank financial institutions: evidence from Ukraine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25162547.svg)](https://doi.org/10.5281/zenodo.25162547)

Data and code for the article *Machine Learning-Based Clustering of Banks and Non-Bank Financial Institutions: Evidence from Ukraine* (*Banks and Bank Systems*).

The study clusters 672 financial institutions supervised by the National Bank of Ukraine at the end of 2025 (59 banks, 57 insurers, 404 financial companies, 60 credit unions and 92 pawnshops) under three scenarios:

| Scenario | Clustering variables | Selected k |
|---|---|---|
| S1 size | log assets, log capital | 3 |
| S2 profitability | ROA (inverse hyperbolic sine) | 3 |
| S3 comprehensive | size index (first principal component of log assets and log capital) and ROA, equal weights | 3 (k = 4 as nested refinement) |

The financial result, ROE and the equity-to-assets ratio are external characteristics: the five reported indicators contain only three independent quantities (FR = ROA·A/100, ROE = ROA·A/K), and ROE depends on sector-specific leverage. Cross-sector comparability is examined by the share of variance explained by institution type, clustering within each type, and pooled clustering of sector-relative indicators; alternative sets of clustering variables show how the effective weights of size and profitability shape the partition. K-Means is the reference algorithm; Ward, Gaussian mixtures and DBSCAN are compared. The number of clusters is chosen by the Kneedle elbow among solutions with bootstrap stability ≥ 0.80, silhouette > 0.25 and smallest cluster ≥ 2% (500 bootstrap replicates, seed 2026).

## Repository structure

```
data/
  Participants_of_financial_ecosystem.csv   source data (Ukrainian number format, UTF-8 with BOM)
  DATA_DICTIONARY.md                        columns, units, parsing rules
src/
  fe_config.py       paths, seed, thresholds
  fe_data.py         reading and cleaning (number parsing, institution types, ROA/ROE recomputed)
  fe_preprocess.py   log and inverse-hyperbolic-sine transformations, outlier diagnostics
  fe_clustering.py   choice of k, bootstrap stability, helpers for K-Means/Ward/GMM/DBSCAN
  fe_scenarios.py    scenarios, size index, effective weights, comparability checks
notebooks/           commented Jupyter notebooks, run in order (outputs included)
  01_data_descriptives_outliers.ipynb          Table 2, Section 3.1, Tables S1-S2
  02_comparability_and_scenarios.ipynb         Tables 1, 3, 4, 7 (Panels A-B), S3
  03_alternatives_within_type_robustness.ipynb Tables 5, 6, 7 (Panel C), S5, S6; DuPont comparison
  04_figures.ipynb                             Figures 1-3 (colour and greyscale)
scripts/
  run_notebooks.py   executes notebooks 01-04 in order and saves them with their outputs
results/
  tables/            the paper's tables as CSV (written by the notebooks)
  figures/           Figures 1-3, colour and greyscale, PNG 300 dpi
  cluster_assignments.csv   cluster membership of every institution (S1, S2, S3, S3 with k = 4)
```

## How to reproduce

```bash
python -m pip install -r requirements.txt
jupyter lab                     # open notebooks/ and run 01 -> 04 in order
# or, without opening Jupyter:
python scripts/run_notebooks.py
```

Notebooks 02 and 03 take several minutes each because every candidate number of clusters is checked on 500 bootstrap samples. The results were produced with Python 3.10, numpy 2.2, pandas 2.3, scipy 1.15 and scikit-learn 1.7; with other versions the K-Means cluster numbers can be permuted, but the partitions are the same. The minimum covariance determinant used in the outlier diagnostics is a randomized algorithm whose result depends on the scikit-learn version (316 flagged institutions with scikit-learn 1.8.0, as reported in the paper; 276 with 1.7.2); the diagnostics do not affect the clustering (see notebook 01).

## Data

Institution-level financial reporting data (total assets, capital, net financial result, ROA, ROE) of the banks and non-bank financial institutions supervised by the National Bank of Ukraine, as of 1 January 2026: balance-sheet items at the end of 2025 and the financial result for 2025. The data were collected by the authors from the Supervisory Statistics section («Наглядова статистика») of the website of the National Bank of Ukraine: https://bank.gov.ua/ua/statistic/supervision-statist. When reusing the data, cite the National Bank of Ukraine as the original source. Two institutions with non-positive capital are excluded from the analysis (N = 672). Columns, units and the parsing rules are described in `data/DATA_DICTIONARY.md`.

## Archived version

Version 1.0.0 of this repository, the version used in the article, is archived in Zenodo: https://doi.org/10.5281/zenodo.25162547

## Licence

The code and the outputs it produces are released under the MIT License (see `LICENSE`). The source data were collected from the website of the National Bank of Ukraine (see Data); when reusing them, cite the National Bank of Ukraine as the original source.
