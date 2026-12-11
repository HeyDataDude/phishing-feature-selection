# Phishing Feature Selection

## Research Question

When the data, split, model, and evaluation stay the same, how much does mean F1 change when a Random Forest uses the 10 highest-ranked features instead of all 30 features?

## Dataset

The data is the UCI Phishing Websites dataset, ID 327, DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X). It contains 11,055 rows and 30 features. The script downloads it with `ucimlrepo`; no manual download is needed.

## What I Compared

I compared the same Random Forest using all 30 features and the 10 highest-ranked features. For each seed, I trained the full model first, ranked features using training data only, and then trained the smaller model with the same settings. No hyperparameter tuning is done.

## Data Split

I used `GroupShuffleSplit` with random state 42 for both split steps. Rows with the same 30 feature values stay in one partition. This prevents identical feature vectors from crossing between train, validation, and test. Duplicate rows are kept, including vectors with conflicting labels. The original feature values are preserved; there is no scaling, normalization, imputation, or duplicate removal. The data has no missing values.

The split is group-aware, not stratified. Since groups cannot be divided, the proportions are approximate:

- Train: 7,650 rows (3,374 phishing, 4,276 legitimate)
- Validation: 1,740 rows (758 phishing, 982 legitimate)
- Test: 1,665 rows (766 phishing, 899 legitimate)

There are zero identical-vector overlaps between every pair of partitions. Training is used to fit models and rank features. Validation is for development checks. Test is kept for final evaluation after the procedure is fixed.

## Model Settings

Each Random Forest has 300 trees, uses Gini, has no maximum depth, uses minimum split size 2 and minimum leaf size 1, considers the square root of features at each split, uses bootstrap sampling, and runs on all CPU cores. The model seeds are 42, 123, 456, 789, and 2026.

Original labels are -1 for phishing and 1 for legitimate. For evaluation, phishing is 1 and legitimate is 0. Phishing is the positive class. I report accuracy, precision, recall, F1, and confusion matrices. Test results do not choose features, thresholds, or model settings.

## Running the Project

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_experiment.py
```

Keep the virtual environment activated when installing packages and running the script. It creates the result files in `results/` and figures in `figures/`.

## Results

Mean clean test results across the five seeds:

| Features | Accuracy | Precision | Recall | F1 | F1 standard deviation |
|---|---:|---:|---:|---:|---:|
| All 30 | 0.956156 | 0.954617 | 0.949869 | 0.952233 | 0.002354 |
| Top 10 | 0.940781 | 0.935794 | 0.935509 | 0.935603 | 0.004353 |

F1 difference (top 10 minus all 30): **-0.016630**.

## Extra Tests

- `overfitting_analysis.csv` compares train and validation scores and their F1 gap.
- The robustness test replaces some test cells with values from shuffled columns at 0%, 5%, 10%, and 20%. It is a synthetic stress test, not a model of real phishing changes. The same corrupted data is used for both feature sets and every seed.
- Failure files record seed 42 clean test mistakes, predictions, probabilities, feature values, and error counts. They show cases to inspect and do not explain why a mistake happened.
- Runtime files measure fit time and prediction time. Prediction timing has 10 warm-up calls and 100 timed calls. Runtime depends on the computer, so compare the two conditions only on the recorded machine.
- `paired_seed_differences.csv` compares both feature sets for each seed. `feature_stability.csv` reports how often each feature appears in the top 10.
- `environment_info.json` records the operating system, CPU, Python, and package versions. The models run on CPU; no GPU is used.

These extra analyses are descriptive. They do not change the model or feature selection.

## Repository Files

- `src/run_experiment.py`: loads the data, runs the experiment, and saves outputs.
- `data/README.md`: dataset source details.
- `results/`: data and split checks, metrics, feature rankings, additional analyses, and experiment settings.
- `figures/`: the methodology, performance, feature, robustness, runtime, seed, and confusion matrix figures.
- `requirements.txt`: pinned package versions.

## Limitations

This UCI dataset is older. Repeated vectors and conflicting labels remain in the data, grouped within one partition. The robustness test is synthetic, and the runtime depends on the machine. Five seeds on one split do not cover all possible models or splits. These results are not proof of production performance against modern phishing attacks.
