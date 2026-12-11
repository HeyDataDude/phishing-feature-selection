# Phishing Feature Selection

## Question

On this dataset, how much does average test F1 change when the same Random Forest uses the top 10 features instead of all 30?

## Data

This project uses the [UCI Phishing Websites dataset](https://doi.org/10.24432/C51W2X), ID 327. It has 11,055 rows and 30 features. The script downloads it when you run the experiment.

## Experiment

I compare two Random Forest models:

- **All 30:** the baseline model.
- **Top 10:** the same model using the 10 features ranked highest by the full model.

Feature ranking uses training data only. I did not tune the model. Test results do not choose features or settings.

I split the data in two steps with `GroupShuffleSplit`. Both steps use random state 42. Rows with the same 30 feature values stay together. Checks found zero matching feature rows across the train, validation, and test sets. Class shares are not forced to match, so the split sizes are close to 70/15/15:

| Split | Rows | Phishing | Legitimate |
|---|---:|---:|---:|
| Train | 7,650 | 3,374 | 4,276 |
| Validation | 1,740 | 758 | 982 |
| Test | 1,665 | 766 | 899 |

There is no scaling, normalization, or imputation. Duplicate rows are kept, including feature rows with conflicting labels. The data has no missing values. The original labels are `-1` for phishing and `1` for legitimate. In this project, phishing is the positive class: `1` means phishing and `0` means legitimate.

Both models use 300 trees, Gini, no depth limit, a minimum split of 2, a minimum leaf size of 1, square-root feature sampling, and bootstrap sampling. They use all CPU cores. The five model seeds are 42, 123, 456, 789, and 2026. I report accuracy, precision, recall, and F1, which combines precision and recall. I also save confusion matrices.

## Run the experiment

From the project folder, create and activate a virtual environment, install the packages, and run the script:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_experiment.py
```

Keep the environment active while installing packages and running the script. It saves files in `results/` and `figures/`.

## Results

Mean test scores across the five seeds:

| Features | Accuracy | Precision | Recall | F1 | F1 std. |
|---|---:|---:|---:|---:|---:|
| All 30 | 0.956156 | 0.954617 | 0.949869 | 0.952233 | 0.002354 |
| Top 10 | 0.940781 | 0.935794 | 0.935509 | 0.935603 | 0.004353 |

The top-10 model's mean F1 was 0.016630 lower.

## Other checks

- Train and validation scores are saved to check for possible overfitting.
- The stress test changes some test values using shuffled values. It is artificial; it does not test on new phishing websites.
- The project saves example errors and measures model fit and prediction time. Prediction timing uses 10 warm-up calls and 100 timed calls. Timing depends on the computer.
- `results/` also contains the settings, split checks, feature rankings, seed comparisons, and computer details.

## Limits

This is an older dataset and one data split. Five seeds show changes in model randomness, not results across new datasets. The stress test is artificial, and these results do not show how the models would work on current phishing websites.
