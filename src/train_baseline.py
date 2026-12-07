from __future__ import annotations

from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "flower_features.npz"
OUTPUT_DIR = PROJECT_ROOT / "models" / "logistic_regression"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SETS = {
    "Flattened pixels (32x32)": "X_flat",
    "Color histogram": "X_color",
    "Shape features": "X_shape",
    "HOG": "X_hog",
}


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def calculate_metrics(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def main() -> None:
    print("FlowerVision | Stage 2B: Logistic Regression Baseline")
    print("-" * 62)

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {FEATURES_PATH}. Run src/extract_features.py first."
        )

    archive = np.load(FEATURES_PATH, allow_pickle=True)
    labels = archive["labels"].astype(str)
    splits = archive["splits"].astype(str)
    classes = sorted(np.unique(labels).tolist())

    train_mask = splits == "train"
    val_mask = splits == "validation"
    test_mask = splits == "test"

    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Train, validation, or test split is empty.")

    print(f"Training images:   {train_mask.sum()}")
    print(f"Validation images: {val_mask.sum()}")
    print(f"Test images:       {test_mask.sum()}")
    print("Classes:", classes)

    comparison_rows = []
    fitted_models = {}

    for display_name, array_key in FEATURE_SETS.items():
        X = archive[array_key].astype(np.float32)

        X_train, y_train = X[train_mask], labels[train_mask]
        X_val, y_val = X[val_mask], labels[val_mask]

        print(f"\nTraining Logistic Regression with: {display_name}")
        print("Feature matrix:", X.shape)

        model = build_model()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)

        convergence_warning = any(
            issubclass(w.category, ConvergenceWarning) for w in caught
        )

        val_predictions = model.predict(X_val)
        metrics = calculate_metrics(y_val, val_predictions)

        row = {
            "representation": display_name,
            "features_per_image": X.shape[1],
            **metrics,
            "convergence_warning": convergence_warning,
        }
        comparison_rows.append(row)
        fitted_models[display_name] = (model, array_key)

        print(
            f"Validation accuracy: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f}"
        )
        if convergence_warning:
            print("[WARNING] Model reached max_iter before full convergence.")

    comparison = pd.DataFrame(comparison_rows).sort_values(
        by="f1_macro", ascending=False
    )
    comparison_path = OUTPUT_DIR / "validation_model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    print("\nVALIDATION COMPARISON")
    print(comparison.to_string(index=False))

    best_name = str(comparison.iloc[0]["representation"])
    best_key = FEATURE_SETS[best_name]
    print(f"\nSelected using validation Macro F1: {best_name}")

    # Final evaluation: refit the selected representation on train + validation,
    # then evaluate once on the held-out test set.
    X_best = archive[best_key].astype(np.float32)
    train_val_mask = train_mask | val_mask

    final_model = build_model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        final_model.fit(X_best[train_val_mask], labels[train_val_mask])

    final_convergence_warning = any(
        issubclass(w.category, ConvergenceWarning) for w in caught
    )

    y_test = labels[test_mask]
    y_test_pred = final_model.predict(X_best[test_mask])
    test_metrics = calculate_metrics(y_test, y_test_pred)

    report = classification_report(
        y_test,
        y_test_pred,
        labels=classes,
        target_names=classes,
        zero_division=0,
    )

    print("\nFINAL HELD-OUT TEST RESULTS")
    print("-" * 45)
    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")
    print("\nClassification report:\n")
    print(report)

    model_path = OUTPUT_DIR / "best_logistic_regression.joblib"
    joblib.dump(final_model, model_path)

    report_path = OUTPUT_DIR / "test_classification_report.txt"
    report_path.write_text(report, encoding="utf-8")

    metadata = {
        "selected_representation": best_name,
        "feature_array_key": best_key,
        "classes": classes,
        "selection_metric": "validation_macro_f1",
        "test_metrics": test_metrics,
        "final_model_convergence_warning": final_convergence_warning,
        "note": (
            "The test set was held out during feature selection and model "
            "comparison, then used once for final evaluation."
        ),
    }
    metadata_path = OUTPUT_DIR / "best_model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_test, y_test_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_title(f"FlowerVision — Test Confusion Matrix\n{best_name}")
    plt.tight_layout()
    cm_path = OUTPUT_DIR / "test_confusion_matrix.png"
    plt.savefig(cm_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(comparison["representation"], comparison["f1_macro"])
    ax.set_title("Validation Macro F1 — Feature Representation Comparison")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    chart_path = OUTPUT_DIR / "validation_feature_comparison.png"
    plt.savefig(chart_path, dpi=160)
    plt.close(fig)

    print("\nSaved outputs:")
    print(" -", comparison_path)
    print(" -", model_path)
    print(" -", report_path)
    print(" -", metadata_path)
    print(" -", cm_path)
    print(" -", chart_path)
    print("\n[ SUCCESS ] Stage 2B completed.")


if __name__ == "__main__":
    main()
