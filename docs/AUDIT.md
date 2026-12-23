# Why version 1 was retired

Version 1 classified countries as developed or developing and reported 98.3% accuracy. Before building on it, the dataset and the evaluation were checked. Neither held up. Every figure below is recomputed by [`audit.py`](../src/economic_status/audit.py) from the [original data](../data/legacy/governance_v1.csv).

## 1. The data was not World Bank data

The file has 150 rows but only 54 distinct country names. Bangladesh appears six times with six different incomes. Singapore appears twice, with populations of 4.66 million and 0.115 million. The real figure for 2024 is 6.04 million. The values look randomly generated around regional averages.

## 2. One column gave away the answer

![Institutional strength by region](../assets/audit.png)

`Institutional_Strength_Base` takes a single value per region. Only two regions score 0.7 or higher, and almost every developed row sits in them. The rule "0.7 or higher means developed" scores **98.7%** with no machine learning at all.

## 3. Accuracy was the wrong yardstick

Only 14 of 150 rows are labelled developed, so always answering "developing" scores 90.7%. On the held-out test set the model reached 93.3% accuracy while finding **1 of 3** developed rows. Balanced accuracy was 66.7%, where 50% is guessing.

## 4. The evaluation leaked

Features were chosen using the full training set before cross-validation, and rows for the same country could land in both training and test folds.

## What changed

| Problem | Version 2 | Guarded by |
|---|---|---|
| Unverifiable data | World Development Indicators with source and checksums | `test_snapshot_matches_manifest` |
| Repeated or impossible rows | One row per country, range checks | `test_validation_rejects_v1_faults` |
| Label leaking into features | Money-denominated series are banned | `test_no_monetary_features` |
| Preprocessing outside the folds | Everything is fitted inside each fold | `test_out_of_fold_never_scores_a_training_row` |
| Accuracy on unbalanced classes | AUC, balanced accuracy, log loss, calibration | `test_performance_has_not_regressed` |
| README drifting from results | Numbers compared with `metrics.json` | `test_readme_numbers_match_metrics` |
