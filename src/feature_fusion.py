from __future__ import annotations

from pathlib import Path
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "flower_features.npz"
OUTPUT_DIR = PROJECT_ROOT / "models" / "feature_fusion"

FEATURE_SETS = {
    "Flattened pixels": "X_flat",
    "Color histogram": "X_color",
    "Shape features": "X_shape",
    "HOG": "X_hog",
}

# Compare the individual representations with a few meaningful combinations.
# Each feature block is standardized using Training data only, then divided
# by sqrt(number of columns) so large blocks do not automatically dominate
# the RBF distance merely because they contain more dimensions.
EXPERIMENTS = {
    "Flattened pixels": ["X_flat"],
    "Color histogram": ["X_color"],
    "Shape features": ["X_shape"],
    "HOG": ["X_hog"],
    "Pixels + Color": ["X_flat", "X_color"],
    "Pixels + HOG": ["X_flat", "X_hog"],
    "Color + HOG": ["X_color", "X_hog"],
    "Pixels + Color + HOG": ["X_flat", "X_color", "X_hog"],
    "All four feature types": ["X_flat", "X_color", "X_shape", "X_hog"],
}

SVM_C = 10.0
SVM_GAMMA = "scale"


def calculate_metrics(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def fit_transform_blocks(
    feature_arrays: dict[str, np.ndarray],
    feature_keys: list[str],
    fit_mask: np.ndarray,
    apply_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, StandardScaler]]:
    """Fit one scaler per block on fit_mask, then build balanced feature blocks."""
    fit_parts = []
    apply_parts = []
    scalers = {}

    for key in feature_keys:
        scaler = StandardScaler()
        fit_scaled = scaler.fit_transform(feature_arrays[key][fit_mask])
        apply_scaled = scaler.transform(feature_arrays[key][apply_mask])

        block_weight = np.sqrt(feature_arrays[key].shape[1])
        fit_parts.append(fit_scaled / block_weight)
        apply_parts.append(apply_scaled / block_weight)
        scalers[key] = scaler

    return (
        np.concatenate(fit_parts, axis=1).astype(np.float32),
        np.concatenate(apply_parts, axis=1).astype(np.float32),
        scalers,
    )


def transform_with_fitted_blocks(
    feature_arrays: dict[str, np.ndarray],
    feature_keys: list[str],
    scalers: dict[str, StandardScaler],
    mask: np.ndarray,
) -> np.ndarray:
    parts = []
    for key in feature_keys:
        scaled = scalers[key].transform(feature_arrays[key][mask])
        block_weight = np.sqrt(feature_arrays[key].shape[1])
        parts.append(scaled / block_weight)
    return np.concatenate(parts, axis=1).astype(np.float32)


def main() -> None:
    print("FlowerVision | Stage 5: Feature Fusion")
    print("=" * 66)

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {FEATURES_PATH}. Run src/extract_features.py first."
        )

    with np.load(FEATURES_PATH, allow_pickle=True) as archive:
        required = {"labels", "splits", *FEATURE_SETS.values()}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Feature archive is missing: {sorted(missing)}")

        labels = archive["labels"].astype(str)
        splits = archive["splits"].astype(str)
        feature_arrays = {
            key: archive[key].astype(np.float32)
            for key in FEATURE_SETS.values()
        }

    if any(len(array) != len(labels) for array in feature_arrays.values()):
        raise ValueError("Feature arrays and labels have different row counts.")
    if len(splits) != len(labels):
        raise ValueError("Split array and labels have different row counts.")

    train_mask = splits == "train"
    val_mask = splits == "validation"

    if not train_mask.any() or not val_mask.any():
        raise ValueError("Training or validation split is empty.")

    y_train = labels[train_mask]
    y_val = labels[val_mask]

    print(f"Training images:   {int(train_mask.sum())}")
    print(f"Validation images: {int(val_mask.sum())}")
    print(f"Experiments:       {len(EXPERIMENTS)}")
    print(f"SVM settings:      C={SVM_C}, gamma={SVM_GAMMA}")
    print("\nOnly Training and Validation are used.")
    print("The Test split is deliberately NOT loaded or evaluated.")

    rows = []

    for experiment_name, feature_keys in EXPERIMENTS.items():
        print(f"\nExperiment: {experiment_name}")
        print("Feature blocks:", feature_keys)

        X_train, X_val, _ = fit_transform_blocks(
            feature_arrays,
            feature_keys,
            train_mask,
            val_mask,
        )

        model = SVC(
            kernel="rbf",
            C=SVM_C,
            gamma=SVM_GAMMA,
            decision_function_shape="ovr",
        )

        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        predictions = model.predict(X_val)
        metrics = calculate_metrics(y_val, predictions)

        rows.append(
            {
                "experiment": experiment_name,
                "feature_blocks": " + ".join(feature_keys),
                "features_per_image": int(X_train.shape[1]),
                **metrics,
                "training_seconds": round(elapsed, 3),
            }
        )

        print(
            f"  Validation Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

    results = pd.DataFrame(rows).sort_values(
        by=["f1_macro", "accuracy"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUTPUT_DIR / "validation_feature_fusion_results.csv"
    results.to_csv(results_path, index=False)

    print("\nVALIDATION RESULTS — BEST FIRST")
    print("-" * 66)
    print(results.to_string(index=False))

    best = results.iloc[0]
    best_name = str(best["experiment"])
    best_keys = EXPERIMENTS[best_name]

    # Refit the selected feature combination on Train + Validation.
    train_val_mask = train_mask | val_mask
    X_train_val, _, final_scalers = fit_transform_blocks(
        feature_arrays,
        best_keys,
        train_val_mask,
        train_val_mask,
    )

    final_model = SVC(
        kernel="rbf",
        C=SVM_C,
        gamma=SVM_GAMMA,
        decision_function_shape="ovr",
    )
    final_model.fit(X_train_val, labels[train_val_mask])

    # Save a bundle containing the exact preprocessing and fitted classifier.
    model_bundle = {
        "feature_keys": best_keys,
        "scalers": final_scalers,
        "block_weights": {
            key: float(np.sqrt(feature_arrays[key].shape[1]))
            for key in best_keys
        },
        "classifier": final_model,
        "C": SVM_C,
        "gamma": SVM_GAMMA,
    }
    model_path = OUTPUT_DIR / "best_feature_fusion_svm.joblib"
    joblib.dump(model_bundle, model_path)

    metadata = {
        "selected_experiment": best_name,
        "feature_array_keys": best_keys,
        "algorithm": "SVM (RBF)",
        "parameters": {"kernel": "rbf", "C": SVM_C, "gamma": SVM_GAMMA},
        "selection_metric": "validation_macro_f1",
        "best_validation_metrics": {
            "accuracy": float(best["accuracy"]),
            "precision_macro": float(best["precision_macro"]),
            "recall_macro": float(best["recall_macro"]),
            "f1_macro": float(best["f1_macro"]),
        },
        "feature_block_scaling": (
            "Each block is standardized using the fit split and divided by "
            "sqrt(number of features) to balance blocks in the RBF distance."
        ),
        "fit_policy": "Final selected model refitted on train + validation.",
        "test_policy": "Test split was not loaded or used in this stage.",
    }
    metadata_path = OUTPUT_DIR / "best_feature_fusion_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    plot_data = results.sort_values("f1_macro", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(plot_data["experiment"], plot_data["f1_macro"])
    ax.set_title("FlowerVision — Feature Fusion (Validation Macro F1)")
    ax.set_xlabel("Validation Macro F1")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.25)
    for bar, score in zip(bars, plot_data["f1_macro"]):
        ax.text(
            min(float(score) + 0.01, 0.96),
            bar.get_y() + bar.get_height() / 2,
            f"{float(score):.3f}",
            va="center",
            fontsize=8,
        )
    plt.tight_layout()
    chart_path = OUTPUT_DIR / "validation_feature_fusion.png"
    plt.savefig(chart_path, dpi=160)
    plt.close(fig)

    print("\nBEST FEATURE FUSION CONFIGURATION")
    print("Experiment:", best_name)
    print("Feature blocks:", best_keys)
    print(f"Validation Macro F1: {float(best['f1_macro']):.4f}")

    print("\nSAVED OUTPUTS")
    print(" -", results_path)
    print(" -", model_path)
    print(" -", metadata_path)
    print(" -", chart_path)
    print("\n[ SUCCESS ] Stage 5 completed.")
    print("The held-out Test split remains untouched.")


if __name__ == "__main__":
    main()
