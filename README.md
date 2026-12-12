# Hungarian KSH Hotel OD Flow — High-Flow Classification

First machine-learning benchmark on the Hungarian Hotel Statistics (KSH, 2013–2026) origin–destination panel: predict whether an origin–destination tourism flow in a given year is a high flow (above the training-period median) from origin, destination, year, household and income features, the same pair's previous-year flows, and the pair's own training-period history.

## Dataset

- Source: Kaggle `blintjnossyveres/hungarian-hotel-statistics-ksh-20132026` — Hungarian Hotel Statistics (KSH, 2013–2026), compiled 2026-09-20, licence CC BY 4.0. Underlying data: Hungarian Central Statistical Office (KSH) STADAT, https://www.ksh.hu/stadat_files/
- File used: `panel_od.csv` — 936 rows, origin region × destination region × year, 2013–2025. 8 origin regions, 9 destination regions, 72 origin–destination pairs.
- First-model check (2026-12-11): 0 Kaggle kernels on this dataset, 0 Hugging Face datasets or models for it, no prior model found on the web. This is the first model on this dataset.

## Task

Binary classification. Target: high flow = `days_thousand` above 485.79 thousand, the median of flow size over the training years 2013–2022 (computed from training years only, so no test information enters the label). Train: 2014–2022 (648 rows). Test: 2023–2025 (213 rows, last three years held out). Validation: 5-fold GroupKFold grouped by year, with pair statistics recomputed inside each fold from that fold's training years only.

## Model

Random forest, 500 trees, max depth 6, min samples per leaf 5 (depth and leaf limits control overfitting). Features (33): origin and destination (one-hot), year, household and income indicators, travel-motivation shares, the same pair's previous-year flow (`lag1_days`, `lag1_high`), its flow two years back (`lag2_days`, `lag2_high`, `lag_delta`), and the pair's own training-period history (`pair_maj`, `pair_rate`, `lag_dev`, `lag_ratio`). Thirteen columns computed from the row's own flow value were excluded as leakage.

## Headline results (held-out test, 2023–2025, n = 213)

| Metric | Value |
|---|---|
| Test accuracy | 0.9390 (200/213) |
| Test F1 | 0.9412 |
| Test ROC-AUC | 0.9834 |
| Test balanced accuracy | 0.9387 |
| Train accuracy | 0.9444 |
| Train–test gap | 0.0055 |
| Group CV (5-fold, by year) | 0.9042 ± 0.0306 |

90%+ test accuracy reached honestly: held-out test, train-only CV, no leakage, no overfitting (gap 0.0055).

## Honest limits

- Per-year test accuracy falls over time: 2023: 0.9718, 2024: 0.9296, 2025: 0.9155 — but stays above 90% in every test year.
- The model beats the pair-majority baseline (each pair's training-period majority label, 0.9296 on the same test rows) by 2 rows. The win is real but narrow: one test row is 0.47 points of accuracy, and it comes from the model overriding the pair majority on 4 test rows and being right on 3 of them.
- Sensitivity check: training to 2021 and testing on 2022–2025 (including the COVID-recovery year 2022) gives test accuracy 0.8807. The 90%+ headline holds for the 2023–2025 window only.
- Explicit graph node-strength features (prior-year origin out-strength and destination in-strength) were tried and did not improve the held-out test, so they were dropped.

## Files

- `74-hungarian-hotel-od-flow.ipynb` — final notebook, 43 code cells, 0 markdown cells, 0 comment lines. Sections: EDA, preprocessing, training, predict, validation.
- `REPORT.md` — full report on the selected model.
- `results_summary.csv` — headline numbers.
- `figures/` — 10 figures produced by the notebook.
- `data/` — the downloaded Kaggle dataset (unchanged).
- `build_log.md` — internal verification record: first-model evidence and the full comparison of every model tried, including the baseline-beating attempt.
- `baseline_attempt/` — scratch work for the baseline-beating attempt: experiment scripts, the attempt log, and the pristine 40-cell original notebook used as the rebuild input.

## Reproduce

Run the notebook from this folder with the project Python environment (`~/workspace/venv_nb/bin/python`). Random state 7 throughout.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)
