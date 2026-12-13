# Data dictionary

## 1. Source file — `Participants_of_financial_ecosystem.csv`

Source: collected by the authors from the Supervisory Statistics section («Наглядова статистика») of the website of the National Bank of Ukraine, https://bank.gov.ua/ua/statistic/supervision-statist, from its sections on banks and on non-bank financial service providers. Reporting date: 1 January 2026. When reusing the data, cite the National Bank of Ukraine as the original source.

The file is in the Ukrainian office format: comma as the decimal separator, spaces (ordinary and non-breaking) as thousands separators, `%` signs in the ratio columns, and UTF-8 with a byte-order mark. The institution type is not a column: the file is organized as blocks, each preceded by a section header row. The first block carries no header and consists of insurance companies (57 entities; 93% of the names contain insurance markers).

| Column (Ukrainian header) | Meaning | Unit |
|---|---|---|
| `Фін. установи` | Section header column; non-empty only in the rows that open a block ("Кредитні спілки", "Ломбарди", "Фінансові компанії", "Банки"; the file starts with the unlabelled block of insurers) | – |
| `Назва` | Institution name as registered | – |
| `Активи, тис. грн` | Total assets | UAH thousand |
| `Капітал, тис грн` | Capital | UAH thousand |
| `фінансовий результат, тис. грн` | Financial result (net profit or loss) | UAH thousand |
| `ROA` | Return on assets as reported (rounded) | % |
| `ROE` | Return on equity as reported (rounded) | % |

Rows: 674 institutions — 60 banks, 57 insurance companies, 405 financial companies, 60 credit unions, 92 pawnshops. The data are as of 1 January 2026: balance-sheet items at the end of 2025 and the financial result for the 2025 financial year.

Processing applied by `fe_data.py`: number parsing, mapping of the section headers to an institution type, assignment of a stable identifier (`BNK001`, `INS001`, `FIN001`, `CRU001`, `PWN001`, … in file order within each type), transliteration of the names, recomputation of ROA and ROE at full precision, and exclusion of two institutions with non-positive capital.

## 2. `results/cluster_assignments.csv`

One row per institution of the analytical sample (*N* = 672), UTF-8, comma-separated; written by notebook 02.

| Field | Meaning |
|---|---|
| `entity_id` | Stable identifier, e.g., `BNK001` |
| `sector` | Legal institution type: Banks, Insurance companies, Financial companies, Credit unions, Pawnshops |
| `name_en` | Transliterated name (KMU 2010 system) |
| `assets`, `capital`, `fin_result` | Total assets, capital and financial result, UAH thousand |
| `roa`, `roe` | Recomputed ratios, % (`roa` = 100 × fin_result / assets; `roe` = 100 × fin_result / capital) |
| `S1_cluster` | K-Means cluster in Scenario 1, size (*k* = 3): 1 Large-scale core, 2 Mid-sized tier, 3 Micro-scale periphery |
| `S2_cluster` | K-Means cluster in Scenario 2, profitability (*k* = 3): 1 High-return, 2 Mainstream, 3 Loss-making |
| `S3_cluster` | K-Means cluster in Scenario 3, comprehensive (*k* = 3): 1 Large-scale incumbents, 2 High-return niche players, 3 Low-margin mass segment |
| `S3_k4_cluster` | Nested refinement of Scenario 3 (*k* = 4): 1–3 as in `S3_cluster`, 4 Distressed micro-entities |

The cluster names are those used in Table 3 of the article.

## 3. `results/tables/`

Each file holds the numbers of one table of the article; the notebook that writes it is given in `README.md`.

| File | Table of the article |
|---|---|
| `Table1_eta2.csv` | Table 1: share of variance explained by institution type (η²) and the Kruskal–Wallis test for each indicator |
| `Table2_descriptives.csv` | Table 2: descriptive statistics by institution type; assets, capital and financial result are medians in UAH million |
| `Table3_profiles.csv` | Table 3: cluster profiles in Scenarios 1–3 and in the *k* = 4 refinement (medians and quartiles, shares, aggregate ROA and ROE, counts by type) |
| `Table4_S1_by_S2.csv` | Table 4: size clusters (rows) by profitability clusters (columns) |
| `Table5_alternatives.csv` | Table 5: alternative sets of clustering variables and their effective weights |
| `Table6_panelA_within_type.csv` | Table 6, Panel A: clustering within each institution type |
| `Table7_panels_AB.csv` | Table 7, Panels A and B: comparison of algorithms and association with institution type |
| `Table7_panelC_robustness.csv` | Table 7, Panel C: robustness checks (ARI with the main partition) |
| `TableS1_distribution_shape.csv` | Table S1: distributional shape before and after transformation |
| `TableS2_top_outliers.csv` | Table S2: the twelve most anomalous institutions by Isolation Forest score |
| `TableS3_k_selection.csv` | Table S3: criteria for the number of clusters, *k* = 2, …, 10 |
| `TableS5_alternative_profiles.csv` | Table S5: cluster profiles of the alternative specifications |
| `TableS6_within_type_profiles.csv` | Table S6: cluster profiles within institution types |

## 4. Conventions

- Monetary values: UAH thousand in the data and result files, except `Table2_descriptives.csv` (UAH million, as in the article). The article reports UAH million, billion or trillion.
- Ratios: per cent; the equity-to-assets ratio is a fraction.
- Missing or undefined values are empty; no imputation was performed.
- Cluster numbers are 1-based in the exported files and 0-based inside the Python code.
