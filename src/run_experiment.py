"""Run the fixed Random Forest feature-selection experiment."""

from __future__ import annotations

import json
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


def make_model(seed: int) -> RandomForestClassifier:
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


def json_counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().sort_index().items()}


def data_verification(X: pd.DataFrame, y_original: pd.Series) -> dict:
    combined = pd.concat([X, y_original.rename("target")], axis=1)
    feature_key = X.astype(str).agg("|".join, axis=1)
    labels_per_feature_key = pd.DataFrame({"key": feature_key, "target": y_original}).groupby("key")["target"].nunique()
    return {
        "dataset": "UCI Phishing Websites",
        "uci_dataset_id": 327,
        "doi": "10.24432/C51W2X",
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": [str(name) for name in X.columns],
        "original_target_labels": sorted(str(value) for value in y_original.unique()),
        "class_counts_original_labels": json_counts(y_original),
        "missing_values_total": int(combined.isna().sum().sum()),
        "missing_values_by_column": {str(k): int(v) for k, v in combined.isna().sum().items() if v},
        "exact_duplicate_rows": int(combined.duplicated(keep=False).sum()),
        "duplicate_feature_vectors": int(X.duplicated(keep=False).sum()),
        "conflicting_labels_for_identical_feature_vectors": int((labels_per_feature_key > 1).sum()),
    }


def save_methodology_figure() -> None:
    steps = [
        "UCI Dataset",
        "↓\nGroup-Aware Split by Unique 30-Feature Vector",
        "↓\nTrain / Validation / Test",
        "↓\nFull Random Forest (30 features)",
        "↓\nTraining-only Feature Importance",
        "↓\nTop 10 Features",
        "↓\nReduced Random Forest",
        "↓\nCompare F1, Precision, Recall, Accuracy",
    ]
    fig, ax = plt.subplots(figsize=(7, 9))
    ax.axis("off")
    for i, text in enumerate(steps):
        ax.text(
            0.5,
            0.96 - i * 0.12,
            text,
            ha="center",
            va="center",
            fontsize=12,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="black"),
        )
    fig.savefig(FIGURES / "methodology_diagram.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_figure(importance: pd.DataFrame) -> None:
    seed_42 = importance[importance["seed"] == 42].sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(seed_42["feature"], seed_42["importance"], color="black")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (seed 42)")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png", dpi=200)
    plt.close(fig)


def save_model_comparison(summary: pd.DataFrame) -> None:
    test = summary[summary["split"] == "test"]
    labels = ["All 30 features", "Top 10 features"]
    feature_sets = ["all_30", "top_10"]
    metrics = [("f1", "F1"), ("precision", "Precision"), ("recall", "Recall"), ("accuracy", "Accuracy")]
    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 6))
    for offset, feature_set, label in [(-width / 2, feature_sets[0], labels[0]), (width / 2, feature_sets[1], labels[1])]:
        values = [float(test.loc[test["feature_set"] == feature_set, f"{metric}_mean"].iloc[0]) for metric, _ in metrics]
        ax.bar(x + offset, values, width, label=label)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.set_title("Model Performance on Test Set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=200)
    plt.close(fig)


def save_confusion_matrix_figure(matrix: np.ndarray, filename: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    image = ax.imshow(matrix, cmap="Greys")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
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


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    print("Loading UCI dataset...")
    dataset = fetch_ucirepo(id=327)
    X = dataset.data.features.copy()
    y_original = dataset.data.targets.iloc[:, 0].copy()
    print(f"Rows: {len(X)}")
    print(f"Features: {X.shape[1]}")
    verification = data_verification(X, y_original)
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
    vector_keys = [tuple(row) for row in X.itertuples(index=False, name=None)]
    vector_sets = {name: {vector_keys[i] for i in indices} for name, indices in [
        ("train", train_idx), ("validation", validation_idx), ("test", test_idx)
    ]}
    overlaps = {
        "train_validation": len(vector_sets["train"] & vector_sets["validation"]),
        "train_test": len(vector_sets["train"] & vector_sets["test"]),
        "validation_test": len(vector_sets["validation"] & vector_sets["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Identical feature vectors cross splits: {overlaps}")
    X_train, X_validation, X_test = X.iloc[train_idx], X.iloc[validation_idx], X.iloc[test_idx]
    y_train, y_validation, y_test = y.iloc[train_idx], y.iloc[validation_idx], y.iloc[test_idx]
    split_diagnostics = {"split_seed": SPLIT_SEED, "group_definition": "identical values across all original features", "overlap_counts": overlaps, "splits": {}}
    for name, indices, split_y in [("train", train_idx, y_train), ("validation", validation_idx, y_validation), ("test", test_idx, y_test)]:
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

    metrics_rows = []
    importance_rows = []
    top_rows = []
    confusion_matrices = {}
    for seed in SEEDS:
        print(f"\nRunning seed {seed}...")
        full_model = make_model(seed)
        full_model.fit(X_train, y_train)
        ranked = pd.DataFrame({"feature": X.columns, "importance": full_model.feature_importances_}).sort_values(
            ["importance", "feature"], ascending=[False, True]
        ).reset_index(drop=True)
        top_features = ranked.head(TOP_K)["feature"].tolist()
        for rank, row in ranked.iterrows():
            importance_rows.append({"seed": seed, "rank": rank + 1, "feature": row["feature"], "importance": row["importance"]})
        for rank, feature in enumerate(top_features, start=1):
            top_rows.append({"seed": seed, "rank": rank, "feature": feature})

        reduced_model = make_model(seed)
        reduced_model.fit(X_train[top_features], y_train)
        for feature_set, model, columns in [("all_30", full_model, X.columns.tolist()), ("top_10", reduced_model, top_features)]:
            for split_name, split_X, split_y in [("validation", X_validation, y_validation), ("test", X_test, y_test)]:
                predictions = model.predict(split_X[columns])
                matrix = confusion_matrix(split_y, predictions, labels=[0, 1])
                metrics_rows.append({
                    "seed": seed,
                    "split": split_name,
                    "feature_set": feature_set,
                    "n_features": len(columns),
                    "accuracy": accuracy_score(split_y, predictions),
                    "precision": precision_score(split_y, predictions, pos_label=1, zero_division=0),
                    "recall": recall_score(split_y, predictions, pos_label=1, zero_division=0),
                    "f1": f1_score(split_y, predictions, pos_label=1, zero_division=0),
                })
                if seed == 42 and split_name == "test":
                    confusion_matrices[feature_set] = matrix

    metrics = pd.DataFrame(metrics_rows)
    summary = metrics.groupby(["feature_set", "split"], as_index=False).agg(
        **{f"{metric}_mean": (metric, "mean") for metric in ["accuracy", "precision", "recall", "f1"]},
        **{f"{metric}_std": (metric, "std") for metric in ["accuracy", "precision", "recall", "f1"]},
    )
    metrics.to_csv(RESULTS / "run_metrics.csv", index=False)
    summary.to_csv(RESULTS / "summary_metrics.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(RESULTS / "feature_importance_by_seed.csv", index=False)
    pd.DataFrame(top_rows).to_csv(RESULTS / "top10_features_by_seed.csv", index=False)

    save_methodology_figure()
    save_feature_importance_figure(pd.DataFrame(importance_rows))
    save_model_comparison(summary)
    save_confusion_matrix_figure(confusion_matrices["all_30"], "confusion_matrix_30_features.png", "Test Confusion Matrix: All 30 Features (seed 42)")
    save_confusion_matrix_figure(confusion_matrices["top_10"], "confusion_matrix_10_features.png", "Test Confusion Matrix: Top 10 Features (seed 42)")
    print("\nDone.")
    print("Results saved to results/")
    print("Figures saved to figures/")


if __name__ == "__main__":
    main()
