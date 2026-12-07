from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "models" / "deep_learning" / "mobilenetv2_features.npz"
OUTPUT_DIR = ROOT / "models" / "deep_learning" / "cross_validation"

N_SPLITS = 5
RANDOM_STATE = 42

# Keep this search deliberately compact. All decisions are made using
# Train + Validation only; the held-out Test split is excluded.
CONFIGS = [
    {"feature_key": "X_gap", "classifier": "rbf_svm", "C": c}
    for c in (1.0, 10.0, 30.0)
] + [
    {"feature_key": "X_gap", "classifier": "linear_svm", "C": c}
    for c in (0.1, 1.0, 10.0)
] + [
    {"feature_key": "X_avgmax", "classifier": "rbf_svm", "C": c}
    for c in (1.0, 10.0, 30.0)
] + [
    {"feature_key": "X_avgmax", "classifier": "linear_svm", "C": c}
    for c in (0.1, 1.0, 10.0)
]


def make_pipeline(config: dict) -> Pipeline:
    if config["classifier"] == "rbf_svm":
        classifier = SVC(
            kernel="rbf",
            C=float(config["C"]),
            gamma="scale",
            decision_function_shape="ovr",
        )
    elif config["classifier"] == "linear_svm":
        classifier = LinearSVC(
            C=float(config["C"]),
            class_weight=None,
            max_iter=30000,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown classifier: {config['classifier']}")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    print("FlowerVision | Stage 12: MobileNetV2 + SVM 5-Fold Model Selection")
    print("=" * 78)

    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Deep feature archive not found: {FEATURES_PATH}\n"
            "Run src/extract_mobilenet_features.py first."
        )

    with np.load(FEATURES_PATH, allow_pickle=False) as archive:
        required = {"X_gap", "X_avgmax", "labels", "splits", "image_paths"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Feature archive is missing: {sorted(missing)}")

        labels_all = archive["labels"].astype(str)
        splits_all = archive["splits"].astype(str)
        paths_all = archive["image_paths"].astype(str)

        if not (len(labels_all) == len(splits_all) == len(paths_all)):
            raise RuntimeError("Feature metadata arrays are not aligned.")

        dev_mask = np.isin(splits_all, ["train", "validation"])
        if not np.any(dev_mask):
            raise RuntimeError("No Train/Validation rows were found.")

        # Test rows are intentionally excluded from model selection.
        y = labels_all[dev_mask]
        X_by_key = {
            "X_gap": archive["X_gap"][dev_mask].astype(np.float32),
            "X_avgmax": archive["X_avgmax"][dev_mask].astype(np.float32),
        }
        dev_paths = paths_all[dev_mask]

    classes = np.unique(y)
    print("Development images (Train + Validation):", len(y))
    print("Test images excluded:", int(np.sum(splits_all == "test")))
    print("Classes:", classes.tolist())
    print("Feature dimensions:", {k: v.shape[1] for k, v in X_by_key.items()})
    print("Configurations:", len(CONFIGS))
    print(f"Cross-validation: Stratified {N_SPLITS}-Fold, random_state={RANDOM_STATE}")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rows = []
    best_config = None
    best_oof_predictions = None
    best_mean_f1 = -1.0
    best_mean_accuracy = -1.0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for config_number, config in enumerate(CONFIGS, start=1):
        feature_key = config["feature_key"]
        X = X_by_key[feature_key]
        oof_predictions = np.empty(len(y), dtype=object)
        fold_metrics = []
        start_config = time.perf_counter()

        model_label = (
            f"{feature_key} | {config['classifier']} | C={config['C']}"
        )
        print(f"\n[{config_number:02d}/{len(CONFIGS):02d}] {model_label}")

        for fold_number, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
            model = make_pipeline(config)
            model.fit(X[train_idx], y[train_idx])
            predictions = model.predict(X[val_idx])
            oof_predictions[val_idx] = predictions

            accuracy = accuracy_score(y[val_idx], predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y[val_idx],
                predictions,
                labels=classes,
                average="macro",
                zero_division=0,
            )

            fold_metrics.append(
                {
                    "accuracy": float(accuracy),
                    "precision_macro": float(precision),
                    "recall_macro": float(recall),
                    "f1_macro": float(f1),
                }
            )
            print(
                f"  Fold {fold_number}/{N_SPLITS}: "
                f"Accuracy={accuracy:.4f} | Macro F1={f1:.4f}"
            )

        mean_accuracy = float(np.mean([m["accuracy"] for m in fold_metrics]))
        mean_precision = float(np.mean([m["precision_macro"] for m in fold_metrics]))
        mean_recall = float(np.mean([m["recall_macro"] for m in fold_metrics]))
        mean_f1 = float(np.mean([m["f1_macro"] for m in fold_metrics]))
        std_accuracy = float(np.std([m["accuracy"] for m in fold_metrics], ddof=1))
        std_f1 = float(np.std([m["f1_macro"] for m in fold_metrics], ddof=1))

        pooled_precision, pooled_recall, pooled_f1, _ = (
            precision_recall_fscore_support(
                y,
                oof_predictions,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        )
        pooled_accuracy = accuracy_score(y, oof_predictions)
        elapsed = time.perf_counter() - start_config

        row = {
            **config,
            "mean_accuracy": mean_accuracy,
            "std_accuracy": std_accuracy,
            "mean_precision_macro": mean_precision,
            "mean_recall_macro": mean_recall,
            "mean_f1_macro": mean_f1,
            "std_f1_macro": std_f1,
            "pooled_accuracy": float(pooled_accuracy),
            "pooled_precision_macro": float(pooled_precision),
            "pooled_recall_macro": float(pooled_recall),
            "pooled_f1_macro": float(pooled_f1),
            "elapsed_seconds": float(elapsed),
        }
        rows.append(row)

        print(
            f"  MEAN: Accuracy={mean_accuracy:.4f} +/- {std_accuracy:.4f} | "
            f"Macro F1={mean_f1:.4f} +/- {std_f1:.4f}"
        )
        print(f"  Pooled OOF Macro F1={pooled_f1:.4f} | Time={elapsed:.1f}s")

        if (mean_f1 > best_mean_f1) or (
            np.isclose(mean_f1, best_mean_f1) and mean_accuracy > best_mean_accuracy
        ):
            best_mean_f1 = mean_f1
            best_mean_accuracy = mean_accuracy
            best_config = dict(config)
            best_oof_predictions = oof_predictions.copy()

    results = pd.DataFrame(rows).sort_values(
        ["mean_f1_macro", "mean_accuracy"],
        ascending=[False, False],
    ).reset_index(drop=True)

    results_path = OUTPUT_DIR / "mobilenet_svm_cv_results.csv"
    results.to_csv(results_path, index=False)

    if best_config is None or best_oof_predictions is None:
        raise RuntimeError("No valid model configuration was evaluated.")

    # Fit the selected configuration on all development data only.
    best_feature_key = best_config["feature_key"]
    final_candidate = make_pipeline(best_config)
    final_candidate.fit(X_by_key[best_feature_key], y)

    model_path = OUTPUT_DIR / "best_mobilenet_svm_candidate.joblib"
    joblib.dump(final_candidate, model_path)

    best_report = classification_report(
        y,
        best_oof_predictions,
        labels=classes,
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    report_path = OUTPUT_DIR / "best_mobilenet_svm_oof_report.txt"
    report_path.write_text(best_report, encoding="utf-8")

    predictions_path = OUTPUT_DIR / "best_mobilenet_svm_oof_predictions.csv"
    pd.DataFrame(
        {
            "image_path": dev_paths,
            "true_label": y,
            "oof_prediction": best_oof_predictions,
            "correct": y == best_oof_predictions,
        }
    ).to_csv(predictions_path, index=False)

    cm = confusion_matrix(y, best_oof_predictions, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted label",
        ylabel="True label",
        title="MobileNetV2 + SVM | Best Configuration | OOF Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.tight_layout()
    cm_path = OUTPUT_DIR / "best_mobilenet_svm_oof_confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)

    best_row = results.iloc[0].to_dict()
    metadata = {
        "stage": 12,
        "backbone": "MobileNetV2 pretrained on ImageNet",
        "feature_key": best_feature_key,
        "feature_dimensions": int(X_by_key[best_feature_key].shape[1]),
        "selected_model": best_config,
        "cross_validation": {
            "method": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "random_state": RANDOM_STATE,
            "development_images": int(len(y)),
            "test_images_excluded": int(np.sum(splits_all == "test")),
            "mean_accuracy": float(best_row["mean_accuracy"]),
            "std_accuracy": float(best_row["std_accuracy"]),
            "mean_macro_f1": float(best_row["mean_f1_macro"]),
            "std_macro_f1": float(best_row["std_f1_macro"]),
            "pooled_oof_accuracy": float(best_row["pooled_accuracy"]),
            "pooled_oof_macro_f1": float(best_row["pooled_f1_macro"]),
        },
        "pipeline": "StandardScaler followed by the selected SVM classifier",
        "test_policy": "Held-out Test split excluded from all model selection and fitting.",
        "note": (
            "The selected configuration was chosen using development-set "
            "cross-validation. Its OOF score is a model-selection result; "
            "the untouched Test split is reserved for one final evaluation."
        ),
    }
    metadata_path = OUTPUT_DIR / "best_mobilenet_svm_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nTOP CONFIGURATIONS")
    print("-" * 78)
    print(
        results[
            [
                "feature_key",
                "classifier",
                "C",
                "mean_accuracy",
                "mean_f1_macro",
                "std_f1_macro",
                "pooled_f1_macro",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nSELECTED CANDIDATE")
    print("Configuration:", best_config)
    print(f"Mean CV Accuracy: {best_row['mean_accuracy']:.4f}")
    print(f"Mean CV Macro F1: {best_row['mean_f1_macro']:.4f}")
    print(f"Pooled OOF Macro F1: {best_row['pooled_f1_macro']:.4f}")

    print("\nSAVED OUTPUTS")
    for path in [
        results_path,
        model_path,
        metadata_path,
        report_path,
        predictions_path,
        cm_path,
    ]:
        print(" -", path)

    print("\n[ SUCCESS ] Stage 12 completed.")
    print("The held-out Test split was not used.")


if __name__ == "__main__":
    main()
