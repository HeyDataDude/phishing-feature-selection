# Phishing Feature Selection

## Research question

How does mean F1 change when a Random Forest uses the 10 highest-ranked features instead of all 30 features in the UCI Phishing Websites dataset?

## About the project

This project compares a Random Forest trained on all 30 features with the same model trained on the 10 most important features. Feature importance is calculated from the training data only.

The dataset is **UCI Phishing Websites**, dataset ID 327, DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X). It has 11,055 rows and 30 features.

## Setup and run

From the repository directory, create and activate a virtual environment, install the pinned packages, and run the experiment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_experiment.py
```

Keep `.venv` activated when running the experiment. It downloads the dataset through `ucimlrepo` and writes results to `results/` and figures to `figures/`.

## Method

The data is split by identical 30-feature vectors using `GroupShuffleSplit` with split seed 42. Rows with the same feature vector, including rows with conflicting labels, stay in one split. No duplicate rows are removed. This prevents identical vectors from crossing between training, validation, and test sets. Because groups stay intact, the split is approximately 70/15/15 rather than exact:

- Train: 7,650 rows
- Validation: 1,740 rows
- Test: 1,665 rows

There are zero identical-vector overlaps between each pair of splits. Identical vectors were common in the dataset, and a regular row-level split allowed them to cross partitions, so this experiment uses a group-aware split as a leakage control.

The two models use all 30 features and the top 10 training-ranked features. Both use the same Random Forest settings: 300 trees, Gini criterion, no maximum depth, minimum split size 2, minimum leaf size 1, square-root feature selection, bootstrap sampling, and all available CPU cores. No hyperparameter tuning is performed.

The model seeds are 42, 123, 456, 789, and 2026. Original labels are -1 for phishing and 1 for legitimate; evaluation labels are 1 for phishing and 0 for legitimate. Phishing is the positive class. Accuracy, precision, recall, F1, and confusion matrices are calculated for validation and test sets. The test set is not used to choose features or model settings.

## Results

Mean test results across the five seeds:

| Features | Accuracy | Precision | Recall | F1 | F1 standard deviation |
|---|---:|---:|---:|---:|---:|
| All 30 | 0.956156 | 0.954617 | 0.949869 | 0.952233 | 0.002354 |
| Top 10 | 0.940781 | 0.935794 | 0.935509 | 0.935603 | 0.004353 |

F1 difference (top 10 minus all 30): **-0.016630**.

## Files

- `src/run_experiment.py` runs the experiment and creates all outputs.
- `data/README.md` describes the dataset source.
- `results/data_summary.json` records dataset checks.
- `results/split_diagnostics.json` records split sizes, class counts, unique vectors, and overlap checks.
- `results/run_metrics.csv` has each seed, feature set, and split's metrics.
- `results/summary_metrics.csv` has metric means and standard deviations.
- `results/feature_importance_by_seed.csv` and `results/top10_features_by_seed.csv` record feature rankings.
- `figures/` contains the methodology, feature importance, performance, and confusion matrix figures.

## Limitations

The dataset is older. Repeated feature vectors and conflicting labels remain in the data, grouped within one split. Five model seeds on one fixed split do not represent every possible model or split. These results should not be treated as production performance against modern phishing attacks.
