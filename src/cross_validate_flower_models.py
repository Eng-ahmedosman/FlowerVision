from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "flower_features.npz"
OUTPUT_DIR = ROOT / "models" / "cross_validation"

FEATURE_KEYS = ["X_flat", "X_color", "X_hog"]
N_SPLITS = 5
RANDOM_STATE = 42

# The existing Stage 5 baseline configuration.
BASELINE_C = 10.0
BASELINE_GAMMA = "scale"

# The Stage 7 candidate configuration selected using the old validation split.
TUNED_C = 10.0
TUNED_GAMMA = "scale"
TUNED_PCA_COMPONENTS = 128
TUNED_WEIGHTS = {
    "X_flat": 1.25,
    "X_color": 1.0,
    "X_hog": 1.0,
}


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def build_baseline_features(
    arrays: dict[str, np.ndarray],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce Stage 5 scaling: fit each scaler on this fold's train rows."""
    train_parts = []
    valid_parts = []

    for key in FEATURE_KEYS:
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(arrays[key][train_idx])
        valid_scaled = scaler.transform(arrays[key][valid_idx])

        block_weight = np.sqrt(arrays[key].shape[1])
        train_parts.append(train_scaled / block_weight)
        valid_parts.append(valid_scaled / block_weight)

    return (
        np.concatenate(train_parts, axis=1).astype(np.float32),
        np.concatenate(valid_parts, axis=1).astype(np.float32),
    )


def build_tuned_features(
    arrays: dict[str, np.ndarray],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce Stage 7 candidate preprocessing without fold leakage."""
    train_blocks: dict[str, np.ndarray] = {}
    valid_blocks: dict[str, np.ndarray] = {}

    # Pixel and color blocks: independent fold-fitted standardization.
    for key in ["X_flat", "X_color"]:
        scaler = StandardScaler()
        train_blocks[key] = scaler.fit_transform(
            arrays[key][train_idx]
        ).astype(np.float32)
        valid_blocks[key] = scaler.transform(
            arrays[key][valid_idx]
        ).astype(np.float32)

    # HOG: scaler -> PCA -> scaler, with every step fitted only on fold training.
    hog_scaler = StandardScaler()
    hog_train = hog_scaler.fit_transform(arrays["X_hog"][train_idx])
    hog_valid = hog_scaler.transform(arrays["X_hog"][valid_idx])

    if TUNED_PCA_COMPONENTS >= min(hog_train.shape):
        raise ValueError(
            "PCA component count must be smaller than both fold-training "
            "sample count and original HOG feature count."
        )

    pca = PCA(
        n_components=TUNED_PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=RANDOM_STATE,
    )
    hog_train = pca.fit_transform(hog_train)
    hog_valid = pca.transform(hog_valid)

    pca_scaler = StandardScaler()
    train_blocks["X_hog"] = pca_scaler.fit_transform(hog_train).astype(np.float32)
    valid_blocks["X_hog"] = pca_scaler.transform(hog_valid).astype(np.float32)

    train_parts = []
    valid_parts = []
    for key in FEATURE_KEYS:
        weight = float(TUNED_WEIGHTS[key])
        dimension_weight = np.sqrt(train_blocks[key].shape[1])

        train_parts.append(
            (train_blocks[key] / dimension_weight) * weight
        )
        valid_parts.append(
            (valid_blocks[key] / dimension_weight) * weight
        )

    return (
        np.concatenate(train_parts, axis=1).astype(np.float32),
        np.concatenate(valid_parts, axis=1).astype(np.float32),
    )


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    title: str,
    output_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    ).plot(ax=ax, xticks_rotation=35, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    print("FlowerVision | Stage 9: Stratified 5-Fold Cross-Validation")
    print("=" * 72)

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {FEATURES_PATH}. Run src\\extract_features.py first."
        )

    # Only development rows are selected. Test rows are excluded from all
    # feature transformations, fitting, predictions, and metrics in this script.
    with np.load(FEATURES_PATH, allow_pickle=True) as archive:
        required = {"labels", "splits", *FEATURE_KEYS}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Feature archive is missing: {sorted(missing)}")

        all_splits = archive["splits"].astype(str)
        all_labels = archive["labels"].astype(str)
        development_idx = np.flatnonzero(
            np.isin(np.char.lower(all_splits), ["train", "validation"])
        )

        if len(development_idx) == 0:
            raise ValueError("No Train/Validation development rows were found.")

        # Slice the development data only; test feature rows are not passed on.
        labels = all_labels[development_idx]
        arrays = {
            key: archive[key][development_idx].astype(np.float32)
            for key in FEATURE_KEYS
        }

    if any(len(arrays[key]) != len(labels) for key in FEATURE_KEYS):
        raise ValueError("Feature arrays and labels have different row counts.")
    if any(not np.isfinite(arrays[key]).all() for key in FEATURE_KEYS):
        raise ValueError("A development feature array contains NaN or infinity.")

    classes = sorted(np.unique(labels).tolist())
    class_counts = pd.Series(labels).value_counts().sort_index()

    print(f"Development images (Train + Validation): {len(labels)}")
    print(f"Classes: {classes}")
    print(f"Folds: {N_SPLITS}")
    print("\nDevelopment images per class:")
    for name, count in class_counts.items():
        print(f"  {name:12s}: {count}")
    print("\nModels compared:")
    print("  1. Original Feature Fusion: Pixels + Color + HOG, SVM C=10, gamma=scale")
    print("  2. Tuned Candidate: HOG PCA=128, pixel weight=1.25, SVM C=10, gamma=scale")
    print("\nTest split is excluded and will not be evaluated.")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    model_names = ["original_baseline", "tuned_candidate"]
    oof_predictions = {
        name: np.empty(len(labels), dtype=object) for name in model_names
    }
    fold_rows = []

    for fold_number, (train_idx, valid_idx) in enumerate(
        cv.split(np.zeros(len(labels)), labels), start=1
    ):
        print(f"\n{'-' * 22} FOLD {fold_number}/{N_SPLITS} {'-' * 22}")
        print(f"Fold training images:   {len(train_idx)}")
        print(f"Fold validation images: {len(valid_idx)}")

        y_train = labels[train_idx]
        y_valid = labels[valid_idx]

        # Model 1: reproduce the original Stage 5 feature-fusion model.
        start = time.perf_counter()
        X_train, X_valid = build_baseline_features(
            arrays, train_idx, valid_idx
        )
        baseline = SVC(
            kernel="rbf",
            C=BASELINE_C,
            gamma=BASELINE_GAMMA,
            decision_function_shape="ovr",
        )
        baseline.fit(X_train, y_train)
        baseline_pred = baseline.predict(X_valid)
        baseline_seconds = time.perf_counter() - start
        baseline_metrics = calculate_metrics(y_valid, baseline_pred)
        oof_predictions["original_baseline"][valid_idx] = baseline_pred

        fold_rows.append({
            "fold": fold_number,
            "model": "original_baseline",
            **baseline_metrics,
            "training_and_preprocessing_seconds": round(baseline_seconds, 3),
        })
        print(
            "Original baseline | "
            f"Accuracy={baseline_metrics['accuracy']:.4f} | "
            f"Macro F1={baseline_metrics['f1_macro']:.4f} | "
            f"Time={baseline_seconds:.1f}s"
        )

        # Model 2: reproduce Stage 7's selected candidate, refitting all
        # scalers and PCA inside this fold to avoid validation-fold leakage.
        start = time.perf_counter()
        X_train_tuned, X_valid_tuned = build_tuned_features(
            arrays, train_idx, valid_idx
        )
        tuned = SVC(
            kernel="rbf",
            C=TUNED_C,
            gamma=TUNED_GAMMA,
            class_weight=None,
            decision_function_shape="ovr",
        )
        tuned.fit(X_train_tuned, y_train)
        tuned_pred = tuned.predict(X_valid_tuned)
        tuned_seconds = time.perf_counter() - start
        tuned_metrics = calculate_metrics(y_valid, tuned_pred)
        oof_predictions["tuned_candidate"][valid_idx] = tuned_pred

        fold_rows.append({
            "fold": fold_number,
            "model": "tuned_candidate",
            **tuned_metrics,
            "training_and_preprocessing_seconds": round(tuned_seconds, 3),
        })
        print(
            "Tuned candidate  | "
            f"Accuracy={tuned_metrics['accuracy']:.4f} | "
            f"Macro F1={tuned_metrics['f1_macro']:.4f} | "
            f"Time={tuned_seconds:.1f}s"
        )

    fold_results = pd.DataFrame(fold_rows)
    summary_rows = []

    for model_name in model_names:
        model_folds = fold_results[fold_results["model"] == model_name]
        row = {"model": model_name, "folds": N_SPLITS}

        for metric in [
            "accuracy", "precision_macro", "recall_macro", "f1_macro"
        ]:
            row[f"{metric}_mean"] = float(model_folds[metric].mean())
            row[f"{metric}_std"] = float(model_folds[metric].std(ddof=1))

        pooled = calculate_metrics(
            labels, oof_predictions[model_name].astype(str)
        )
        row.update({
            f"oof_{key}": value for key, value in pooled.items()
        })
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_path = OUTPUT_DIR / "five_fold_results.csv"
    summary_path = OUTPUT_DIR / "five_fold_summary.csv"
    fold_results.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)

    prediction_frame = pd.DataFrame({
        "true_label": labels,
        "original_baseline_prediction": oof_predictions["original_baseline"].astype(str),
        "tuned_candidate_prediction": oof_predictions["tuned_candidate"].astype(str),
    })
    prediction_path = OUTPUT_DIR / "five_fold_oof_predictions.csv"
    prediction_frame.to_csv(prediction_path, index=False)

    baseline_report = classification_report(
        labels,
        oof_predictions["original_baseline"].astype(str),
        labels=classes,
        target_names=classes,
        zero_division=0,
    )
    tuned_report = classification_report(
        labels,
        oof_predictions["tuned_candidate"].astype(str),
        labels=classes,
        target_names=classes,
        zero_division=0,
    )

    (OUTPUT_DIR / "original_baseline_oof_report.txt").write_text(
        baseline_report, encoding="utf-8"
    )
    (OUTPUT_DIR / "tuned_candidate_oof_report.txt").write_text(
        tuned_report, encoding="utf-8"
    )

    save_confusion_matrix(
        labels,
        oof_predictions["original_baseline"].astype(str),
        classes,
        "Original Feature Fusion - 5-Fold OOF",
        OUTPUT_DIR / "original_baseline_oof_confusion_matrix.png",
    )
    save_confusion_matrix(
        labels,
        oof_predictions["tuned_candidate"].astype(str),
        classes,
        "Tuned Candidate - 5-Fold OOF",
        OUTPUT_DIR / "tuned_candidate_oof_confusion_matrix.png",
    )

    metadata = {
        "stage": "Stage 9 - Stratified 5-Fold Cross-Validation",
        "development_rows": int(len(labels)),
        "class_counts": {
            str(k): int(v) for k, v in class_counts.items()
        },
        "n_splits": N_SPLITS,
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "test_policy": "Test rows were excluded from all CV processing and metrics.",
        "models": {
            "original_baseline": {
                "feature_blocks": FEATURE_KEYS,
                "preprocessing": "Fold-fitted StandardScaler per block, divide each block by sqrt(original feature count).",
                "classifier": "SVC RBF",
                "C": BASELINE_C,
                "gamma": BASELINE_GAMMA,
            },
            "tuned_candidate": {
                "feature_blocks": FEATURE_KEYS,
                "preprocessing": "Fold-fitted StandardScaler for pixels/color; HOG StandardScaler -> PCA(128) -> StandardScaler; divide by sqrt(block dimensions).",
                "feature_weights": TUNED_WEIGHTS,
                "classifier": "SVC RBF",
                "C": TUNED_C,
                "gamma": TUNED_GAMMA,
            },
        },
        "interpretation_warning": (
            "This CV is a development/stability comparison, not a fully independent "
            "unbiased estimate: the candidate configuration was previously selected "
            "using the old validation split, which is included in Train+Validation here. "
            "Do not use these CV results to claim performance on unseen external data."
        ),
    }
    metadata_path = OUTPUT_DIR / "cross_validation_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nFIVE-FOLD SUMMARY (mean +/- standard deviation)")
    print("=" * 72)
    for _, row in summary.iterrows():
        print(f"\n{row['model']}")
        for metric in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
            print(
                f"  {metric}: {row[f'{metric}_mean']:.4f} "
                f"+/- {row[f'{metric}_std']:.4f}"
            )
        print("  Pooled OOF Macro F1:", f"{row['oof_f1_macro']:.4f}")

    print("\nSAVED OUTPUTS")
    for path in [
        fold_path,
        summary_path,
        prediction_path,
        OUTPUT_DIR / "original_baseline_oof_report.txt",
        OUTPUT_DIR / "tuned_candidate_oof_report.txt",
        OUTPUT_DIR / "original_baseline_oof_confusion_matrix.png",
        OUTPUT_DIR / "tuned_candidate_oof_confusion_matrix.png",
        metadata_path,
    ]:
        print(" -", path)

    print("\n[ SUCCESS ] Five-fold cross-validation completed.")
    print("No model was replaced. No Test rows were evaluated.")


if __name__ == "__main__":
    main()
