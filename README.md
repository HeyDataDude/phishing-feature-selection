# Phishing Feature Selection Experiment

## Research question

When the dataset, split, model settings, and evaluation procedure are held constant, how much does the mean F1-score of a Random Forest phishing classifier change when the input is reduced from all 30 available features to the 10 highest-ranked features on the UCI Phishing Websites dataset?

## Project description

This repository contains a small, reproducible experiment comparing a Random Forest trained on all available features with a second Random Forest trained on the ten features ranked highest by training-only feature importance.

The dataset is the UCI Machine Learning Repository **Phishing Websites** dataset, ID 327, DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X).

## Repository structure

```text
src/run_experiment.py              Experiment and output generation
data/README.md                     Dataset provenance note
results/                           CSV and JSON results
figures/                           PNG figures
requirements.txt                   Pinned Python dependencies
```

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_experiment.py
```

Activate `.venv` before installing dependencies and keep it activated when running the experiment. The script downloads UCI Phishing Websites dataset 327 (11,055 rows and 30 features) through `ucimlrepo` and regenerates every file in `results/` and `figures/`.

## Experimental method

- One fixed group-aware split, with split seed 42. Groups are defined by identical values across all 30 original features; `GroupShuffleSplit` first assigns approximately 70% to training and 30% to a temporary set, then divides that temporary set approximately equally between validation and test. Actual proportions vary because groups stay intact.
- The realized split is 7,650 training rows, 1,740 validation rows, and 1,665 test rows. No identical feature vectors cross between any pair of splits.
- Random Forest seeds: 42, 123, 456, 789, and 2026.
- Every model uses 300 trees, Gini criterion, unlimited depth, `max_features="sqrt"`, bootstrap sampling, and the other default settings specified in the project brief.
- No hyperparameter tuning is performed.
- The full model is trained first. Its training-only `feature_importances_` values rank the features for that seed.
- A second model with the same configuration and seed is trained using exactly the ten highest-ranked features.
- Phishing is encoded as the positive class (`1`); legitimate is encoded as `0`.
- Accuracy, precision, recall, F1-score, and confusion matrices are calculated for validation and test data.

The test set is not used to choose features or model settings. Identical feature vectors were common in this dataset, and a normal row-level split allowed duplicate feature configurations to cross partitions. To control this leakage, every row sharing the same 30-feature vector is assigned to one partition. Duplicate rows are not deleted; vectors with conflicting labels also remain together in the same partition. The actual split proportions are approximate because groups cannot be divided. This is a leakage-control decision, not a novel method.

## Results

These are the final group-aware test results, averaged across the five model seeds. The F1 difference is top 10 minus all 30.

| Feature set | Accuracy | Precision | Recall | F1 | F1 standard deviation |
|---|---:|---:|---:|---:|---:|
| All 30 features | 0.956156 | 0.954617 | 0.949869 | 0.952233 | 0.002354 |
| Top 10 features | 0.940781 | 0.935794 | 0.935509 | 0.935603 | 0.004353 |

Mean test F1 difference (top 10 minus all 30): **−0.016630**.

## Outputs

- `results/data_summary.json`: dataset dimensions, labels, class counts, missing values, and duplicate checks.
- `results/run_metrics.csv`: one row per seed, feature set, and split.
- `results/summary_metrics.csv`: means and standard deviations across seeds.
- `results/feature_importance_by_seed.csv`: full ranking and importance values for each seed.
- `results/top10_features_by_seed.csv`: ten selected features for each seed.
- `figures/`: methodology, importance, comparison, and seed-42 test confusion-matrix figures.

## Limitations

The dataset is older. Repeated vectors and conflicting labels are retained within their assigned group. The fixed split and small set of seeds provide a reproducible comparison, not an estimate of all possible model variability. Results should not be interpreted as production performance against modern phishing attacks.
