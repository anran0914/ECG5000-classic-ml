from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RANDOM_STATE = 42
CLASSES = [1, 2, 3, 4, 5]


def load_split(filename: str) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(DATA_DIR / filename)
    if frame.isna().any().any():
        raise ValueError(f"{filename} contains missing values")
    expected_columns = [f"att{i}" for i in range(1, 141)] + ["target"]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f"{filename} has unexpected columns")
    if not set(frame["target"]).issubset(CLASSES):
        raise ValueError(f"{filename} contains unexpected class labels")
    return frame.drop(columns="target"), frame["target"].astype(int)


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def per_class_report(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, dict]:
    return classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0,
    )


def baseline_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "RBF SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        C=10,
                        gamma="scale",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def aligned_kmeans_predictions(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, KMeans]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)
    model = KMeans(
        n_clusters=len(CLASSES),
        n_init=30,
        random_state=RANDOM_STATE,
    )
    clusters = model.fit_predict(train_scaled)

    overlap = np.array(
        [
            [
                np.sum((y_train.to_numpy() == true_class) & (clusters == cluster))
                for cluster in range(len(CLASSES))
            ]
            for true_class in CLASSES
        ]
    )
    true_indices, cluster_indices = linear_sum_assignment(-overlap)
    cluster_to_class = {
        cluster: CLASSES[true_index]
        for true_index, cluster in zip(true_indices, cluster_indices)
    }
    return (
        np.array([cluster_to_class.get(c, CLASSES[0]) for c in clusters]),
        np.array(
            [
                cluster_to_class.get(c, CLASSES[0])
                for c in model.predict(test_scaled)
            ]
        ),
        model,
    )


def tuning_search(model_name: str, cv: StratifiedKFold) -> GridSearchCV:
    pca = ("pca", PCA(random_state=RANDOM_STATE))
    scaler = ("scaler", StandardScaler())

    if model_name == "Logistic Regression":
        pipeline = Pipeline(
            [
                scaler,
                pca,
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        parameters = {
            "pca__n_components": [30, 60, None],
            "classifier__C": [0.1, 1, 10],
        }
    elif model_name == "Random Forest":
        pipeline = Pipeline(
            [
                scaler,
                pca,
                (
                    "classifier",
                    RandomForestClassifier(
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        parameters = {
            "pca__n_components": [30, 60, None],
            "classifier__n_estimators": [200, 400],
            "classifier__max_depth": [None, 12],
        }
    else:
        pipeline = Pipeline(
            [
                scaler,
                pca,
                (
                    "classifier",
                    SVC(random_state=RANDOM_STATE),
                ),
            ]
        )
        parameters = {
            "pca__n_components": [30, 60, None],
            "classifier__C": [1, 10, 100],
            "classifier__gamma": ["scale", 0.01],
            "classifier__class_weight": [None, "balanced"],
        }

    return GridSearchCV(
        pipeline,
        parameters,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )


def save_data_overview(
    y_train: pd.Series,
    y_test: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> None:
    counts = pd.DataFrame(
        {
            "train": y_train.value_counts().reindex(CLASSES, fill_value=0),
            "test": y_test.value_counts().reindex(CLASSES, fill_value=0),
        }
    )
    counts.index.name = "class"
    counts.to_csv(RESULTS_DIR / "class_distribution.csv")

    combined_x = pd.concat([X_train, X_test], ignore_index=True)
    combined_y = pd.concat([y_train, y_test], ignore_index=True)
    time_axis = np.arange(1, 141)

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    counts.plot(kind="bar", ax=axes[0], color=["#3875b8", "#df7d3a"])
    axes[0].set_yscale("log")
    axes[0].set_title("Class distribution")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Samples (log scale)")
    axes[0].legend(["Training", "Test"])
    axes[0].grid(axis="y", alpha=0.25)

    for label in CLASSES:
        mask = combined_y.to_numpy() == label
        mean_curve = combined_x.loc[mask].mean(axis=0).to_numpy()
        axes[1].plot(time_axis, mean_curve, label=f"Class {label}")
    axes[1].set_title("Mean ECG waveform by class")
    axes[1].set_xlabel("Time point")
    axes[1].set_ylabel("Standardized-amplitude value")
    axes[1].legend(ncol=2)
    axes[1].grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "01_data_overview.png", dpi=180)
    plt.close(figure)


def save_learning_curves(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    rows: list[dict] = []

    for axis, (name, model) in zip(axes, models.items()):
        sizes, train_scores, validation_scores = learning_curve(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            train_sizes=np.linspace(0.2, 1.0, 5),
            n_jobs=-1,
            shuffle=True,
            random_state=RANDOM_STATE,
            error_score="raise",
        )
        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        validation_mean = validation_scores.mean(axis=1)
        validation_std = validation_scores.std(axis=1)

        axis.plot(sizes, train_mean, marker="o", label="Training")
        axis.fill_between(
            sizes, train_mean - train_std, train_mean + train_std, alpha=0.15
        )
        axis.plot(sizes, validation_mean, marker="s", label="Validation")
        axis.fill_between(
            sizes,
            validation_mean - validation_std,
            validation_mean + validation_std,
            alpha=0.15,
        )
        axis.set_title(name)
        axis.set_xlabel("Training samples")
        axis.set_ylabel("Macro F1")
        axis.set_ylim(0, 1.05)
        axis.grid(alpha=0.25)
        axis.legend()

        for size, train_value, validation_value in zip(
            sizes, train_mean, validation_mean
        ):
            rows.append(
                {
                    "model": name,
                    "training_samples": int(size),
                    "train_macro_f1": train_value,
                    "validation_macro_f1": validation_value,
                }
            )

    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "02_learning_curves.png", dpi=180)
    plt.close(figure)
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "learning_curve_values.csv", index=False
    )


def save_confusion_matrices(
    predictions: dict[str, np.ndarray], y_test: pd.Series, filename: str
) -> None:
    panel_count = len(predictions)
    columns = 2 if panel_count > 1 else 1
    rows = int(np.ceil(panel_count / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(11 if columns == 2 else 6, 4.5 * rows),
    )
    flat_axes = np.atleast_1d(axes).reshape(-1)
    for axis, (name, y_pred) in zip(flat_axes, predictions.items()):
        matrix = confusion_matrix(y_test, y_pred, labels=CLASSES)
        image = axis.imshow(matrix, cmap="Blues")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.set_title(name)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_xticks(range(len(CLASSES)), CLASSES)
        axis.set_yticks(range(len(CLASSES)), CLASSES)
        threshold = matrix.max() / 2
        for row in range(len(CLASSES)):
            for column in range(len(CLASSES)):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                )

    figure.tight_layout()
    figure.savefig(FIGURES_DIR / filename, dpi=180)
    plt.close(figure)


def save_model_comparison(metric_table: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(metric_table))
    width = 0.36
    axis.bar(
        positions - width / 2,
        metric_table["accuracy"],
        width,
        label="Accuracy",
    )
    axis.bar(
        positions + width / 2,
        metric_table["macro_f1"],
        width,
        label="Macro F1",
    )
    axis.set_xticks(positions, metric_table["model"], rotation=12, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Supervised and unsupervised model comparison")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    for index, row in metric_table.iterrows():
        axis.text(
            index - width / 2,
            row["accuracy"] + 0.015,
            f"{row['accuracy']:.3f}",
            ha="center",
            fontsize=8,
        )
        axis.text(
            index + width / 2,
            row["macro_f1"] + 0.015,
            f"{row['macro_f1']:.3f}",
            ha="center",
            fontsize=8,
        )
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "04_model_comparison.png", dpi=180)
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    X_train, y_train = load_split("ECG5000_TRAIN.csv")
    X_test, y_test = load_split("ECG5000_TEST.csv")
    if len(X_train) != 500 or len(X_test) != 4500:
        raise ValueError("Unexpected ECG5000 split sizes")

    save_data_overview(y_train, y_test, X_train, X_test)

    # shortcut: use 2-fold CV because class 5 has only two training examples;
    # upgrade to 5-fold CV when more minority examples are available.
    cv_splits = 2
    cv_repeats = 10
    learning_cv = StratifiedKFold(
        n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE
    )
    tuning_cv = RepeatedStratifiedKFold(
        n_splits=cv_splits,
        n_repeats=cv_repeats,
        random_state=RANDOM_STATE,
    )
    models = baseline_models()
    predictions: dict[str, np.ndarray] = {}
    baseline_rows: list[dict] = []
    reports: dict[str, dict] = {}

    save_learning_curves(models, X_train, y_train, learning_cv)

    for model_name, model in models.items():
        started = time.perf_counter()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        elapsed = time.perf_counter() - started
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=tuning_cv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        predictions[model_name] = y_pred
        reports[model_name] = per_class_report(y_test, y_pred)
        baseline_rows.append(
            {
                "model": model_name,
                "method_type": "supervised",
                **evaluate_predictions(y_test, y_pred),
                "cv_macro_f1_mean": cv_scores.mean(),
                "cv_macro_f1_std": cv_scores.std(),
                "fit_predict_seconds": elapsed,
            }
        )

    _, test_aligned, _ = aligned_kmeans_predictions(
        X_train.to_numpy(),
        y_train,
        X_test.to_numpy(),
    )
    predictions["K-Means"] = test_aligned
    reports["K-Means"] = per_class_report(y_test, test_aligned)
    baseline_rows.append(
        {
            "model": "K-Means",
            "method_type": "unsupervised",
            **evaluate_predictions(y_test, test_aligned),
            "cv_macro_f1_mean": np.nan,
            "cv_macro_f1_std": np.nan,
            "adjusted_rand_index": adjusted_rand_score(y_test, test_aligned),
            "normalized_mutual_information": normalized_mutual_info_score(
                y_test, test_aligned
            ),
            "fit_predict_seconds": np.nan,
        }
    )

    baseline_metrics = pd.DataFrame(baseline_rows)
    baseline_metrics.to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)
    with (RESULTS_DIR / "class_reports.json").open("w", encoding="utf-8") as stream:
        json.dump(reports, stream, ensure_ascii=False, indent=2)
    save_confusion_matrices(
        predictions, y_test, "03_confusion_matrices.png"
    )
    save_model_comparison(baseline_metrics)

    supervised_metrics = baseline_metrics[
        baseline_metrics["method_type"] == "supervised"
    ]
    best_name = supervised_metrics.loc[
        supervised_metrics["cv_macro_f1_mean"].idxmax(), "model"
    ]
    search = tuning_search(best_name, tuning_cv)
    started = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - started
    optimized_predictions = search.predict(X_test)
    optimized_metrics = evaluate_predictions(y_test, optimized_predictions)
    reports["Optimized " + best_name] = per_class_report(
        y_test, optimized_predictions
    )
    with (RESULTS_DIR / "class_reports.json").open("w", encoding="utf-8") as stream:
        json.dump(reports, stream, ensure_ascii=False, indent=2)

    baseline_best = baseline_metrics.loc[
        baseline_metrics["model"] == best_name
    ].iloc[0]
    optimization_table = pd.DataFrame(
        [
            {
                "stage": "Baseline",
                "model": best_name,
                **{
                    key: baseline_best[key]
                    for key in [
                        "accuracy",
                        "macro_precision",
                        "macro_recall",
                        "macro_f1",
                        "weighted_f1",
                    ]
                },
            },
            {
                "stage": "Optimized",
                "model": best_name,
                **optimized_metrics,
            },
        ]
    )
    optimization_table.to_csv(
        RESULTS_DIR / "optimization_metrics.csv", index=False
    )

    best_parameters = {
        key.replace("classifier__", "").replace("pca__", "pca_"): value
        for key, value in search.best_params_.items()
    }
    optimization_summary = {
        "selected_baseline_model": best_name,
        "selection_metric": "repeated_cv_macro_f1",
        "cv_splits": cv_splits,
        "cv_repeats": cv_repeats,
        "cv_total_fits": tuning_cv.get_n_splits(),
        "cv_macro_f1": search.best_score_,
        "best_parameters": best_parameters,
        "tuning_seconds": elapsed,
        "tuned_candidate_count": len(search.cv_results_["params"]),
    }
    with (RESULTS_DIR / "optimization_summary.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(optimization_summary, stream, ensure_ascii=False, indent=2)

    save_confusion_matrices(
        {"Optimized " + best_name: optimized_predictions},
        y_test,
        "05_optimized_confusion_matrix.png",
    )

    runtime_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "random_state": RANDOM_STATE,
    }
    with (RESULTS_DIR / "runtime_versions.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(runtime_versions, stream, indent=2)

    print(baseline_metrics.to_string(index=False))
    print("\nOptimized model:", best_name)
    print(json.dumps(optimization_summary, ensure_ascii=False, indent=2))
    print("\nOptimization metrics:")
    print(optimization_table.to_string(index=False))


if __name__ == "__main__":
    main()
