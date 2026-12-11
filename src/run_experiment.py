"""Run the fixed Random Forest feature-selection experiment."""

import json
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from ucimlrepo import fetch_ucirepo


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEEDS = [42, 123, 456, 789, 2026]
SPLIT_SEED = 42
TOP_K = 10
ROBUSTNESS_SEED = 31415


def make_model(seed):
    return RandomForestClassifier(
        n_estimators=300,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        n_jobs=-1,
        random_state=seed,
    )


def json_counts(series):
    counts = {}
    for label, count in series.value_counts().sort_index().items():
        counts[str(label)] = int(count)
    return counts


def data_verification(X, y_original):
    combined = pd.concat([X, y_original.rename("target")], axis=1)
    feature_key = X.astype(str).agg("|".join, axis=1)
    labels_by_feature = pd.DataFrame({"key": feature_key, "target": y_original})
    labels_per_feature_key = labels_by_feature.groupby("key")["target"].nunique()
    missing_by_column = combined.isna().sum()
    missing_values = {}
    for column, count in missing_by_column.items():
        if count:
            missing_values[str(column)] = int(count)
    return {
        "dataset": "UCI Phishing Websites",
        "uci_dataset_id": 327,
        "doi": "10.24432/C51W2X",
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "original_target_labels": sorted(str(value) for value in y_original.unique()),
        "class_counts_original_labels": json_counts(y_original),
        "missing_values_total": int(combined.isna().sum().sum()),
        "missing_values_by_column": missing_values,
        "exact_duplicate_rows": int(combined.duplicated(keep=False).sum()),
        "duplicate_feature_vectors": int(X.duplicated(keep=False).sum()),
        "conflicting_labels_for_identical_feature_vectors": int((labels_per_feature_key > 1).sum()),
    }


def save_methodology_figure():
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.axis("off")
    boxes = {
        "data": (0.5, 0.94, "UCI Phishing Websites Dataset\nData Checks"),
        "group": (0.5, 0.80, "Group by Identical 30-Feature Vector"),
        "split": (0.5, 0.66, "Group-Aware Train / Validation / Test Split"),
        "full": (0.25, 0.48, "Random Forest\nAll 30 Features"),
        "rank": (0.74, 0.48, "Training-Only\nFeature Importance"),
        "top": (0.74, 0.33, "Top 10 Features"),
        "small": (0.74, 0.19, "Same Random Forest\nTop 10 Features"),
        "eval": (0.5, 0.05, "Validation / Final Test Evaluation\nMetrics, Confusion Matrices, Seed Variation\nRobustness, Failures, Runtime"),
    }
    for x, y, label in boxes.values():
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black"))
    arrows = [("data", "group"), ("group", "split"), ("split", "full"), ("split", "rank"),
              ("rank", "top"), ("top", "small"), ("full", "eval"), ("small", "eval")]
    for start, end in arrows:
        x1, y1, _ = boxes[start]
        x2, y2, _ = boxes[end]
        ax.annotate("", xy=(x2, y2 + 0.045), xytext=(x1, y1 - 0.045),
                    arrowprops=dict(arrowstyle="->", color="black"))
    fig.savefig(FIGURES / "methodology_diagram.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_figure(importance):
    seed_42 = importance[importance["seed"] == 42].sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(seed_42["feature"], seed_42["importance"], color="black")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (seed 42)")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png", dpi=200)
    plt.close(fig)


def save_model_comparison(summary):
    test = summary[summary["split"] == "test"]
    metrics = [("f1", "F1"), ("precision", "Precision"), ("recall", "Recall"), ("accuracy", "Accuracy")]
    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 6))
    model_labels = [
        (-width / 2, "all_30", "All 30 features"),
        (width / 2, "top_10", "Top 10 features"),
    ]
    for offset, feature_set, label in model_labels:
        values = []
        errors = []
        for metric, _ in metrics:
            row = test[test["feature_set"] == feature_set].iloc[0]
            values.append(float(row[f"{metric}_mean"]))
            errors.append(float(row[f"{metric}_std"]))
        ax.bar(x + offset, values, width, yerr=errors, capsize=4, label=label)
    metric_labels = ["F1", "Precision", "Recall", "Accuracy"]
    ax.set_xticks(x, metric_labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.set_title("Model Performance on Test Set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=200)
    plt.close(fig)


def save_robustness_figure(summary):
    fig, ax = plt.subplots(figsize=(8, 5))
    for feature_set, label in [("all_30", "All 30 Features"), ("top_10", "Top 10 Features")]:
        rows = summary[summary["feature_set"] == feature_set].sort_values("corruption_rate")
        ax.errorbar(rows["corruption_rate"] * 100, rows["f1_mean"], yerr=rows["f1_std"], marker="o", capsize=4, label=label)
    ax.set_xlabel("Corrupted cells (%)")
    ax.set_ylabel("Mean F1")
    ax.set_title("Synthetic Feature-Corruption Stress Test")
    ax.set_xticks([0, 5, 10, 20])
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "robustness_comparison.png", dpi=200)
    plt.close(fig)


def save_runtime_figure(summary):
    fig, ax = plt.subplots(figsize=(7, 5))
    rows = summary.set_index("feature_set").loc[["all_30", "top_10"]]
    ax.bar(["All 30 Features", "Top 10 Features"], rows["mean_prediction_ms"],
           yerr=rows["mean_prediction_ms_std"], capsize=5, color="black")
    ax.set_ylabel("Mean time per test prediction call (ms)")
    ax.set_title("Inference Runtime")
    fig.tight_layout()
    fig.savefig(FIGURES / "runtime_comparison.png", dpi=200)
    plt.close(fig)


def save_f1_seed_figure(metrics):
    test = metrics[metrics["split"] == "test"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for feature_set, label in [("all_30", "All 30 Features"), ("top_10", "Top 10 Features")]:
        rows = test[test["feature_set"] == feature_set].sort_values("seed")
        ax.plot(rows["seed"].astype(str), rows["f1"], marker="o", label=label)
    ax.set_xlabel("Model seed")
    ax.set_ylabel("Test F1")
    ax.set_title("Test F1 by Seed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "f1_by_seed.png", dpi=200)
    plt.close(fig)


def calculate_metrics(y_true, predictions):
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, predictions, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, predictions, pos_label=1, zero_division=0),
    }


def save_environment_info():
    packages = {}
    for package in ["ucimlrepo", "numpy", "pandas", "scikit-learn", "matplotlib"]:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    info = {
        "operating_system": platform.system(),
        "platform": platform.platform(),
        "machine_architecture": platform.machine(),
        "processor": platform.processor() or "not automatically detected",
        "logical_cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "gpu_used": False,
        "ram": "not automatically detected",
        "package_versions": packages,
    }
    (RESULTS / "environment_info.json").write_text(json.dumps(info, indent=2) + "\n")


def save_confusion_matrix_figure(matrix, filename, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    image = ax.imshow(matrix, cmap="Greys")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label (rows)")
    ax.set_title(title + "\nColumns: predicted label")
    ax.set_xticks([0, 1], ["Legitimate (0)", "Phishing (1)"])
    ax.set_yticks([0, 1], ["Legitimate (0)", "Phishing (1)"])
    threshold = matrix.max() / 2 if matrix.max() else 0
    for row in range(2):
        for col in range(2):
            ax.text(col, row, int(matrix[row, col]), ha="center", va="center", color="white" if matrix[row, col] > threshold else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    print("Loading UCI dataset...")
    dataset = fetch_ucirepo(id=327)
    X = dataset.data.features.copy()
    y_original = dataset.data.targets.iloc[:, 0].copy()
    print(f"Rows: {len(X)}")
    print(f"Features: {X.shape[1]}")
    verification = data_verification(X, y_original)
    print("\nChecking data...")
    print(f"Missing values: {verification['missing_values_total']}")
    (RESULTS / "data_summary.json").write_text(json.dumps(verification, indent=2) + "\n")

    y = y_original.map({-1: 1, 1: 0}).astype(int)
    groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]
    all_indices = np.arange(len(X))
    print("\nCreating group-aware split...")
    first_split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SPLIT_SEED)
    train_pos, temporary_pos = next(first_split.split(all_indices, y, groups))
    train_idx, temporary_idx = all_indices[train_pos], all_indices[temporary_pos]
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SPLIT_SEED)
    validation_pos, test_pos = next(second_split.split(temporary_idx, y.iloc[temporary_idx], groups[temporary_idx]))
    validation_idx, test_idx = temporary_idx[validation_pos], temporary_idx[test_pos]
    vector_keys = []
    for row in X.itertuples(index=False, name=None):
        vector_keys.append(tuple(row))
    vector_sets = {}
    split_indices = {
        "train": train_idx,
        "validation": validation_idx,
        "test": test_idx,
    }
    for name, indices in split_indices.items():
        vector_sets[name] = set()
        for index in indices:
            vector_sets[name].add(vector_keys[index])
    overlaps = {
        "train_validation": len(vector_sets["train"] & vector_sets["validation"]),
        "train_test": len(vector_sets["train"] & vector_sets["test"]),
        "validation_test": len(vector_sets["validation"] & vector_sets["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Identical feature vectors cross splits: {overlaps}")
    X_train, X_validation, X_test = X.iloc[train_idx], X.iloc[validation_idx], X.iloc[test_idx]
    y_train, y_validation, y_test = y.iloc[train_idx], y.iloc[validation_idx], y.iloc[test_idx]
    expected_counts = [(7650, 3374, 4276), (1740, 758, 982), (1665, 766, 899)]
    actual_counts = []
    for split_y in [y_train, y_validation, y_test]:
        actual_counts.append((len(split_y), int((split_y == 1).sum()), int((split_y == 0).sum())))
    if actual_counts != expected_counts:
        raise RuntimeError(f"Group split counts changed: {actual_counts}")
    split_diagnostics = {
        "split_seed": SPLIT_SEED,
        "group_definition": "identical values across all original features",
        "vector_overlap_counts": overlaps,
        "overlap_counts": overlaps,
        "exact_duplicate_rows": verification["exact_duplicate_rows"],
        "duplicate_feature_vectors": verification["duplicate_feature_vectors"],
        "conflicting_label_vectors": verification["conflicting_labels_for_identical_feature_vectors"],
        "splits": {},
    }
    split_data = [
        ("train", train_idx, y_train),
        ("validation", validation_idx, y_validation),
        ("test", test_idx, y_test),
    ]
    for name, indices, split_y in split_data:
        count = len(indices)
        phishing = int((split_y == 1).sum())
        legitimate = int((split_y == 0).sum())
        split_diagnostics["splits"][name] = {
            "rows": count, "percentage_total": count / len(X) * 100,
            "phishing_count": phishing, "legitimate_count": legitimate,
            "phishing_percentage": phishing / count * 100,
            "legitimate_percentage": legitimate / count * 100,
            "unique_feature_vectors": len(vector_sets[name]),
        }
    (RESULTS / "split_diagnostics.json").write_text(json.dumps(split_diagnostics, indent=2) + "\n")
    print(f"Train: {len(train_idx)}")
    print(f"Validation: {len(validation_idx)}")
    print(f"Test: {len(test_idx)}")
    print("\nRunning main experiment...")

    metrics_rows = []
    overfitting_rows = []
    importance_rows = []
    top_rows = []
    confusion_matrices = {}
    models = {}
    selected_features = {}
    failure_predictions = {}
    fit_rows = []
    for seed in SEEDS:
        print(f"Seed {seed}")
        full_model = make_model(seed)
        fit_start = time.perf_counter()
        full_model.fit(X_train, y_train)
        fit_rows.append({"seed": seed, "feature_set": "all_30", "n_features": X.shape[1], "fit_time_seconds": time.perf_counter() - fit_start})
        ranked = pd.DataFrame({"feature": X.columns, "importance": full_model.feature_importances_}).sort_values(
            ["importance", "feature"], ascending=[False, True]
        ).reset_index(drop=True)
        top_features = ranked.head(TOP_K)["feature"].tolist()
        for rank, row in ranked.iterrows():
            importance_rows.append({"seed": seed, "rank": rank + 1, "feature": row["feature"], "importance": row["importance"]})
        for rank, feature in enumerate(top_features, start=1):
            top_rows.append({"seed": seed, "rank": rank, "feature": feature})

        reduced_model = make_model(seed)
        fit_start = time.perf_counter()
        reduced_model.fit(X_train[top_features], y_train)
        fit_rows.append({"seed": seed, "feature_set": "top_10", "n_features": len(top_features), "fit_time_seconds": time.perf_counter() - fit_start})
        models[(seed, "all_30")] = full_model
        models[(seed, "top_10")] = reduced_model
        selected_features[seed] = top_features
        if seed == 42:
            failure_predictions["all_30"] = (full_model.predict(X_test), full_model.predict_proba(X_test)[:, 1])
            failure_predictions["top_10"] = (reduced_model.predict(X_test[top_features]), reduced_model.predict_proba(X_test[top_features])[:, 1])
        model_data = [
            ("all_30", full_model, list(X.columns)),
            ("top_10", reduced_model, top_features),
        ]
        for feature_set, model, columns in model_data:
            train_scores = calculate_metrics(y_train, model.predict(X_train[columns]))
            validation_scores = calculate_metrics(y_validation, model.predict(X_validation[columns]))
            overfitting_rows.append({
                "seed": seed, "feature_set": feature_set,
                **{f"train_{name}": score for name, score in train_scores.items()},
                **{f"validation_{name}": score for name, score in validation_scores.items()},
                "f1_gap": train_scores["f1"] - validation_scores["f1"],
            })
        for feature_set, model, columns in model_data:
            evaluation_splits = [
                ("validation", X_validation, y_validation),
                ("test", X_test, y_test),
            ]
            for split_name, split_X, split_y in evaluation_splits:
                predictions = model.predict(split_X[columns])
                matrix = confusion_matrix(split_y, predictions, labels=[0, 1])
                metrics_rows.append({
                    "seed": seed,
                    "split": split_name,
                    "feature_set": feature_set,
                    "n_features": len(columns),
                    **calculate_metrics(split_y, predictions),
                })
                if seed == 42 and split_name == "test":
                    confusion_matrices[feature_set] = matrix

    metrics = pd.DataFrame(metrics_rows)
    summary_rows = []
    for (feature_set, split_name), group in metrics.groupby(["feature_set", "split"]):
        row = {"feature_set": feature_set, "split": split_name}
        for metric in ["accuracy", "precision", "recall", "f1"]:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    metrics.to_csv(RESULTS / "run_metrics.csv", index=False)
    summary.to_csv(RESULTS / "summary_metrics.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(RESULTS / "feature_importance_by_seed.csv", index=False)
    top_table = pd.DataFrame(top_rows)
    top_table.to_csv(RESULTS / "top10_features_by_seed.csv", index=False)

    clean_test = metrics[metrics["split"] == "test"].set_index(["seed", "feature_set"])
    paired_rows = []
    for seed in SEEDS:
        full = clean_test.loc[(seed, "all_30")]
        top = clean_test.loc[(seed, "top_10")]
        row = {"seed": seed}
        for metric in ["accuracy", "precision", "recall", "f1"]:
            row[f"full30_{metric}"] = full[metric]
            row[f"top10_{metric}"] = top[metric]
            row[f"{metric}_difference"] = top[metric] - full[metric]
        paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(RESULTS / "paired_seed_differences.csv", index=False)
    print(f"Mean paired F1 difference: {paired['f1_difference'].mean():.6f}")
    print(f"Paired F1 difference standard deviation: {paired['f1_difference'].std():.6f}")

    importance_table = pd.DataFrame(importance_rows)
    stability_rows = []
    for feature in X.columns:
        selected = top_table[top_table["feature"] == feature]
        feature_importances = importance_table[importance_table["feature"] == feature]
        stability_rows.append({
            "feature": feature,
            "times_selected_in_top10": len(selected),
            "selection_percentage": len(selected) / len(SEEDS) * 100,
            "mean_rank_when_selected": selected["rank"].mean() if len(selected) else "not selected",
            "mean_importance": feature_importances["importance"].mean(),
        })
    stability = pd.DataFrame(stability_rows).sort_values(
        ["times_selected_in_top10", "feature"], ascending=[False, True]
    )
    stability.to_csv(RESULTS / "feature_stability.csv", index=False)
    for count in [5, 4, 3]:
        names = stability.loc[stability["times_selected_in_top10"] == count, "feature"].tolist()
        print(f"Features selected {count}/5 seeds: {', '.join(names) if names else 'None'}")

    config = {
        "dataset_name": "UCI Phishing Websites",
        "dataset_id": 327,
        "dataset_doi": "10.24432/C51W2X",
        "positive_class": "phishing (1)",
        "label_mapping": {"-1": 1, "1": 0},
        "split_method": "GroupShuffleSplit",
        "split_random_state_first": 42,
        "split_random_state_second": 42,
        "intended_split_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "actual_train_rows": len(train_idx),
        "actual_validation_rows": len(validation_idx),
        "actual_test_rows": len(test_idx),
        "model_seeds": SEEDS,
        "random_forest_hyperparameters": {
            "n_estimators": 300, "criterion": "gini", "max_depth": None,
            "min_samples_split": 2, "min_samples_leaf": 1,
            "max_features": "sqrt", "bootstrap": True, "n_jobs": -1,
        },
        "top_k_features": TOP_K,
        "primary_metric": "F1",
        "supporting_metrics": ["accuracy", "precision", "recall", "confusion matrix"],
        "robustness_seed": ROBUSTNESS_SEED,
        "robustness_corruption_levels": [0.0, 0.05, 0.10, 0.20],
        "runtime_warmup_runs": 10,
        "runtime_measured_runs": 100,
    }
    (RESULTS / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n")

    overfitting = pd.DataFrame(overfitting_rows)
    overfitting.to_csv(RESULTS / "overfitting_analysis.csv", index=False)
    overfitting_summary = overfitting.groupby("feature_set").agg(["mean", "std"])
    overfitting_summary.to_csv(RESULTS / "overfitting_summary.csv")

    print("\nRunning robustness test...")
    # Use the same corrupted test data for both models and all seeds.
    robustness_rows = []
    rng = np.random.default_rng(ROBUSTNESS_SEED)
    for rate in [0.00, 0.05, 0.10, 0.20]:
        corrupted = X_test.copy()
        for column in X.columns:
            permuted = rng.permutation(X_test[column].to_numpy())
            replace = rng.random(len(X_test)) < rate
            corrupted.loc[:, column] = np.where(replace, permuted, X_test[column].to_numpy())
        for seed in SEEDS:
            model_data = [
                ("all_30", list(X.columns)),
                ("top_10", selected_features[seed]),
            ]
            for feature_set, columns in model_data:
                model = models[(seed, feature_set)]
                scores = calculate_metrics(y_test, model.predict(corrupted[columns]))
                robustness_rows.append({"seed": seed, "feature_set": feature_set, "corruption_rate": rate, **scores})
    robustness = pd.DataFrame(robustness_rows)
    robustness.to_csv(RESULTS / "robustness_metrics.csv", index=False)
    robustness_summary_rows = []
    for (feature_set, rate), group in robustness.groupby(["feature_set", "corruption_rate"]):
        row = {"feature_set": feature_set, "corruption_rate": rate}
        for metric in ["accuracy", "precision", "recall", "f1"]:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std()
        robustness_summary_rows.append(row)
    robustness_summary = pd.DataFrame(robustness_summary_rows)
    robustness_summary.to_csv(RESULTS / "robustness_summary.csv", index=False)

    # Seed 42 gives one fixed set of clean test cases to inspect.
    full_pred, full_prob = failure_predictions["all_30"]
    top_pred, top_prob = failure_predictions["top_10"]
    cases = X_test.copy()
    cases.insert(0, "row_index", X_test.index)
    cases.insert(1, "true_label", y_test.to_numpy())
    cases["full_prediction"] = full_pred
    cases["top10_prediction"] = top_pred
    cases["full_phishing_probability"] = full_prob
    cases["top10_phishing_probability"] = top_prob
    full_correct = full_pred == y_test.to_numpy()
    top_correct = top_pred == y_test.to_numpy()
    case_categories = []
    for i, (truth, p_full, p_top) in enumerate(zip(y_test.to_numpy(), full_pred, top_pred)):
        labels = []
        if full_correct[i] and top_correct[i]:
            labels.append("both models correct")
        if not full_correct[i] and not top_correct[i]:
            labels.append("both models wrong")
        if full_correct[i] and not top_correct[i]:
            labels.append("full correct / top-10 wrong")
        if top_correct[i] and not full_correct[i]:
            labels.append("top-10 correct / full wrong")
        if truth == 1 and p_full == 0:
            labels.append("full-model false negative")
        if truth == 0 and p_full == 1:
            labels.append("full-model false positive")
        if truth == 1 and p_top == 0:
            labels.append("top-10 false negative")
        if truth == 0 and p_top == 1:
            labels.append("top-10 false positive")
        case_categories.append("; ".join(labels))
    cases["failure_categories"] = case_categories
    error_cases = cases[(~full_correct) | (~top_correct)].copy()
    error_cases.to_csv(RESULTS / "failure_cases_seed42.csv", index=False)
    summary_rows = []
    category_names = [
        "both models correct", "both models wrong", "full correct / top-10 wrong", "top-10 correct / full wrong",
        "full-model false negative", "full-model false positive", "top-10 false negative", "top-10 false positive",
    ]
    for category in category_names:
        summary_rows.append({"category": category, "count": sum(category in cell.split("; ") for cell in cases["failure_categories"])})
    pd.DataFrame(summary_rows).to_csv(RESULTS / "failure_summary.csv", index=False)
    representatives = []
    selections = [
        ("full-model false negative", (cases.true_label == 1) & (cases.full_prediction == 0), "full_phishing_probability", True),
        ("top-10 false negative", (cases.true_label == 1) & (cases.top10_prediction == 0), "top10_phishing_probability", True),
        ("full correct / top-10 wrong", full_correct & ~top_correct, "top10_phishing_probability", False),
    ]
    for category, mask, probability, ascending in selections:
        chosen = cases[mask].sort_values(probability, ascending=ascending).head(5).copy()
        chosen.insert(0, "representative_category", category)
        representatives.append(chosen)
    pd.concat(representatives).to_csv(RESULTS / "representative_failures.csv", index=False)

    print("Running runtime test...")
    runtime_rows = []
    for seed in SEEDS:
        for feature_set, columns in [("all_30", X.columns.tolist()), ("top_10", selected_features[seed])]:
            model = models[(seed, feature_set)]
            test_features = X_test[columns]
            for _ in range(10):
                model.predict(test_features)
            durations = []
            for _ in range(100):
                start = time.perf_counter()
                model.predict(test_features)
                durations.append(time.perf_counter() - start)
            mean_ms = float(np.mean(durations)) * 1000
            runtime_rows.append({
                "seed": seed, "feature_set": feature_set, "n_features": len(columns),
                "test_samples": len(test_features), "mean_prediction_ms": mean_ms,
                "median_prediction_ms": float(np.median(durations)) * 1000,
                "std_prediction_ms": float(np.std(durations, ddof=1)) * 1000,
                "microseconds_per_sample": mean_ms * 1000 / len(test_features),
            })
    runtime = pd.DataFrame(runtime_rows)
    runtime.to_csv(RESULTS / "runtime_metrics.csv", index=False)
    runtime.groupby("feature_set", as_index=False).agg(
        mean_prediction_ms=("mean_prediction_ms", "mean"),
        mean_prediction_ms_std=("mean_prediction_ms", "std"),
        microseconds_per_sample=("microseconds_per_sample", "mean"),
        microseconds_per_sample_std=("microseconds_per_sample", "std"),
    ).to_csv(RESULTS / "runtime_summary.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(RESULTS / "training_runtime_metrics.csv", index=False)
    save_environment_info()

    print("Saving results...")
    save_methodology_figure()
    save_feature_importance_figure(pd.DataFrame(importance_rows))
    save_model_comparison(summary)
    save_robustness_figure(robustness_summary)
    save_runtime_figure(runtime.groupby("feature_set", as_index=False).agg(
        mean_prediction_ms=("mean_prediction_ms", "mean"), mean_prediction_ms_std=("mean_prediction_ms", "std")
    ))
    save_f1_seed_figure(metrics)
    save_confusion_matrix_figure(confusion_matrices["all_30"], "confusion_matrix_30_features.png", "Test Confusion Matrix: All 30 Features (seed 42)")
    save_confusion_matrix_figure(confusion_matrices["top_10"], "confusion_matrix_10_features.png", "Test Confusion Matrix: Top 10 Features (seed 42)")
    print("\nDone.")
    print("Results saved to results/")
    print("Figures saved to figures/")


if __name__ == "__main__":
    main()
