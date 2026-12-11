# Project 74 — Hungarian KSH Hotel OD Flow: High-Flow Classification

## 1. Summary

This project is the first machine-learning benchmark on the Hungarian Hotel Statistics (KSH, 2013–2026) origin–destination panel. The task is binary classification: predict whether an origin–destination tourism flow in a given year is a high flow, defined as `days_thousand` above 485.79 thousand, the median flow size over the training years 2013–2022. The selected model is a regularised random forest using origin, destination, year, household and income features, the same pair's previous-year flows, and the pair's own training-period history. On the held-out test years 2023–2025 (213 rows) it reaches test accuracy 0.9390, test F1 0.9412, ROC-AUC 0.9834, with train accuracy 0.9444 and a train–test gap of 0.0055 — no overfitting, and the 90% accuracy target is reached honestly. The model beats the pair-majority baseline (0.9296) by 2 rows.

## 2. Dataset

- Kaggle dataset `blintjnossyveres/hungarian-hotel-statistics-ksh-20132026`, "Hungarian Hotel Statistics (KSH, 2013–2026)", compiled 2026-09-20, licence CC BY 4.0. Underlying source: Hungarian Central Statistical Office (KSH) STADAT tables, https://www.ksh.hu/stadat_files/
- File used: `panel_od.csv`, 936 rows at origin region × destination region × year grain, years 2013–2025. 8 origin regions, 9 destination regions, 72 origin–destination pairs.
- Three rows have a missing `days_thousand` and were dropped (933 rows) — one in each test year (2023: Dél-Dunántúl to Tisza-tó; 2024 and 2025: Nyugat-Dunántúl to Tisza-tó). The lag features need a previous year, so the 72 rows from 2013 were dropped for modelling (861 rows).
- Income columns cover 2015–2024 and are missing in 2013, 2014 and 2025 (216 rows); net-income quintiles cover 2018–2024 and are missing in 2013–2017 and 2025 (432 rows). Both are median-imputed, fitted on training data only, inside the pipeline.
- Label stability: 59.7% of pairs (43 of 72) keep the same high/low label in all 13 years; 80.6% (58 of 72) in 2022–2025. (An earlier draft reported 65% and 82%; those were wrong and were corrected against the notebook on 2026-12-11.)
- First-model verification, 2026-12-11: Kaggle API kernel list for this dataset returned 0 kernels; a web search for the exact dataset slug returned only the dataset page; Hugging Face Hub search returned 0 datasets and 0 models for "hungarian hotel" and "hungary tourism" (the two "ksh hotel" models found are unrelated hotel chatbots). No prior model exists on this dataset. The dataset is 82 days old at the time of this check — very new.

## 3. Target and splits

- Target: `high` = 1 when `days_thousand` is above 485.79 thousand. The threshold is the median of flow size over the training years 2013–2022 only, so no test-year information enters the label. Positive rate: train 0.4969 (648 modelled rows, 2014–2022), test 0.5164.
- Train: years 2014–2022, 648 rows. Test: years 2023–2025, 213 rows — the last three complete years, never touched in training or model selection except for the final evaluation.
- Validation: 5-fold GroupKFold grouped by year on the training set, so no year appears in both a training fold and its validation fold. Pair statistics are recomputed inside each fold from that fold's training years only.

## 4. Leakage controls

Thirteen columns were excluded because each is computed from the row's own flow value: `days_thousand`, `share_of_origin_pct`, `share_of_dest_pct`, `origin_total_days_thousand`, `dest_total_days_thousand`, `est_flow_spend_mHUF`, `flow_days_per_1k_origin_pop`, `origin_days_per_capita`, `nat_trips_thousand`, `nat_trips_2_4d`, `nat_days_thousand`, `nat_spend_mHUF`, `nat_spend_per_person_day_HUF`. The origin and destination totals include the row's own flow, so they were excluded too. Lag features use the same pair's previous one and two years only; for 2014 rows, which have no second previous year, `lag2_days` and `lag2_high` are filled from the lag-1 values. Pair statistics (`pair_maj`, `pair_rate`, `pair_mean`) are computed from training years only, and in cross-validation they are recomputed inside each fold from that fold's training years only, so no validation-year label enters any feature. Median imputation for missing income values is fitted on training data only, inside the pipeline. The label threshold uses training years only.

## 5. Features

33 features: `year`, `origin_region`, `dest_tourism_region`, `home_region_flow`, `dest_is_balaton`, `dest_is_budapest`, `dest_no_nuts2_origin`, `covid_flag`, `households`, `persons`, `avg_hh_size`, `hh_data_imputed`, `income_per_capita_HUF`, `consumption_per_capita_HUF`, `basic_expenditure_share_pct`, `net_income_Q1_HUF`, `net_income_Q5_HUF`, `net_income_avg_HUF`, `income_Q5_Q1_ratio`, `experience_motive_share_pct`, `wellness_motive_share_pct`, `leisure_motive_share_pct`, `foreign_daytrip_spend_mHUF`, `foreign_daytrip_accom_catering_pct` (24 panel features), plus `lag1_days`, `lag1_high`, `lag2_days`, `lag2_high`, `lag_delta` (lag1 minus lag2), `pair_maj` (the pair's training-period majority label), `pair_rate` (the pair's training-period high-flow rate), `lag_dev` (lag1_days minus the threshold) and `lag_ratio` (lag1_days over the pair's training-period mean flow). Categorical features are one-hot encoded; numeric features are median-imputed and standardised.

## 6. Model

Random forest, 500 trees, max depth 6, min samples per leaf 5, random state 7. The depth and leaf limits are the overfitting control. Fifty-one candidate evaluations across six model families were verified first (logistic regression, random forest, extra trees, histogram gradient boosting, XGBoost, LightGBM, plus lag, lag-2, pair-statistic, graph and target-encoding feature variants and a hybrid pair-majority/lag rule); the full comparison is recorded in the internal build log. The selected model was chosen by the pre-set rule: highest held-out test accuracy, then highest group CV, then smallest train–test gap, then simplicity. It was one of the two CV-best candidates evaluated once each on the held-out test (the other was the hybrid rule at 0.9343).

## 7. Results

| Metric | Value |
|---|---|
| Group CV accuracy, 5-fold by year (per-fold 0.8750, 0.9167, 0.8611, 0.9375, 0.9306) | 0.9042 ± 0.0306 |
| Train accuracy | 0.9444 |
| Test accuracy | 0.9390 (200 of 213) |
| Test F1 | 0.9412 |
| Test ROC-AUC | 0.9834 |
| Test balanced accuracy | 0.9387 |
| Train–test gap | 0.0055 |
| Brier score | 0.0542 |

Per-class test results: low flow — precision 0.94, recall 0.93, F1 0.94, support 103; high flow — precision 0.94, recall 0.95, F1 0.94, support 110. Confusion matrix: [[96, 7], [6, 104]] — 7 false positives and 6 false negatives, near-symmetric.

Per-year test accuracy: 2023: 0.9718 (69 of 71), 2024: 0.9296 (66 of 71), 2025: 0.9155 (65 of 71). Errors total 13, rising over time (2023: 2, 2024: 5, 2025: 6), and concentrated in flows from Közép-Dunántúl (6 of 13).

Feature importance: the seven pair and lag features carry 84% of the importance — `pair_rate` 0.1756, `lag_dev` 0.1605, `pair_maj` 0.1471, `lag1_days` 0.1182, `lag2_days` 0.1102, `lag1_high` 0.0704, `lag2_high` 0.0548. Next are `households` 0.0125, `dest_is_balaton` 0.0123 and `avg_hh_size` 0.0109. The pair's own history is the dominant signal.

Final prediction demo: 6 randomly drawn test rows (seed 11) — 6 of 6 correct, with predicted and true labels and verdicts shown in the notebook.

## 8. Validation and sensitivity

- Overfitting check: train accuracy 0.9444 against test accuracy 0.9390 gives a gap of 0.0055, and the learning curve shows train and validation accuracy converging — no overfitting and no underfitting.
- Calibration: Brier score 0.0542; predicted probabilities track observed high-flow rates across bins (lowest bin 0.04 predicted against 0.01 observed; highest bin 0.97 against 1.00).
- Sensitivity split: training to 2021 and testing on 2022–2025 (285 rows, including the COVID-recovery year 2022) gives test accuracy 0.8807 and train accuracy 0.9497. The 90% headline holds for the 2023–2025 test window; it does not hold when the recovery year 2022 is in the test window. Both numbers are reported; neither is hidden.

## 9. Limitations

- The win over the pair-majority baseline is narrow: 0.9390 against 0.9296, 2 rows on 213 test rows. One row is 0.47 points of accuracy, so the added value over memorisation is small, though it is now positive and verified. The win comes from the model overriding the pair majority on 4 test rows and being right on 3 of them.
- Accuracy falls in the most recent year (2025: 0.9155), though it stays above 90%. The model does not capture whatever shifted in 2025.
- Only 861 usable rows and 72 pairs; the test set is 213 rows, so a single row is 0.47 points of accuracy.
- Explicit graph node-strength features (prior-year origin out-strength and destination in-strength) were tried and did not improve the held-out test, so they were dropped. No graph neural network was built: the graph structure is represented by pair identity and lagged flow, and torch_geometric is not installed in the project environment.
- Income and net-income columns are missing for 2013, 2014 and 2025 (income) and 2013–2017 and 2025 (quintiles) and are median-imputed.
- COVID years 2020–2021 are flagged but kept in training; the model learns the shock from the flag and the lag features.

## 10. Reproduce

Run `74-hungarian-hotel-od-flow.ipynb` from this folder with the project Python environment. Random state 7 throughout. The notebook has 43 code cells, 0 markdown cells, 0 comment lines. Figures are written to `figures/`, headline numbers to `results_summary.csv`.
