from __future__ import annotations

import json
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

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "models" / "deep_learning" / "mobilenetv2_features.npz"
MODEL_PATH = (
    ROOT
    / "models"
    / "deep_learning"
    / "cross_validation"
    / "best_mobilenet_svm_candidate.joblib"
)
OUTPUT_DIR = ROOT / "models" / "deep_learning" / "final_test"

# Reference results from the previously evaluated models on this same Test split.
REFERENCE_RESULTS = {
    "Original Feature Fusion": {"accuracy": 0.6608, "macro_f1": 0.6558},
    "Tuned Handcrafted Fusion": {"accuracy": 0.6362, "macro_f1": 0.6272},
}


def load_predictor(saved_object):
    """Support either a directly saved sklearn Pipeline or a model bundle."""
    if hasattr(saved_object, "predict"):
        return saved_object

    if isinstance(saved_object, dict):
        for key in ("pipeline", "model", "classifier"):
            candidate = saved_object.get(key)
            if hasattr(candidate, "predict"):
                return candidate

    raise TypeError(
        "The saved candidate does not contain a usable sklearn predictor. "
        "Inspect the joblib artifact and update load_predictor()."
    )


def main() -> None:
    print("FlowerVision | Stage 13: Final Held-Out Test Evaluation")
    print("=" * 72)
    print("Model: MobileNetV2 AVG+MAX features + RBF SVM (C=10)")
    print("The Test split is being evaluated now, after model selection.")

    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Feature archive not found: {FEATURES_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Selected candidate not found: {MODEL_PATH}")

    saved_object = joblib.load(MODEL_PATH)
    model = load_predictor(saved_object)

    with np.load(FEATURES_PATH, allow_pickle=False) as archive:
        required = {"X_avgmax", "labels", "splits", "image_paths"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Feature archive is missing: {sorted(missing)}")

        labels = archive["labels"].astype(str)
        splits = archive["splits"].astype(str)
        image_paths = archive["image_paths"].astype(str)

        test_mask = splits == "test"
        X_test = archive["X_avgmax"][test_mask].astype(np.float32)
        y_test = labels[test_mask]
        test_paths = image_paths[test_mask]

    if len(X_test) == 0:
        raise RuntimeError("No Test rows were found in the feature archive.")
    if not (len(X_test) == len(y_test) == len(test_paths)):
        raise RuntimeError("Test features, labels, and paths are not aligned.")

    expected_features = getattr(model, "n_features_in_", None)
    if expected_features is not None and int(expected_features) != X_test.shape[1]:
        raise ValueError(
            f"Feature mismatch: model expects {expected_features}, "
            f"but Test features contain {X_test.shape[1]}."
        )

    classes = np.asarray(getattr(model, "classes_", np.unique(y_test))).astype(str)
    predictions = model.predict(X_test).astype(str)

    accuracy = accuracy_score(y_test, predictions)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=classes,
            average="weighted",
            zero_division=0,
        )
    )

    report_text = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "model": "MobileNetV2 AVG+MAX + RBF SVM",
        "feature_key": "X_avgmax",
        "feature_dimensions": int(X_test.shape[1]),
        "test_images": int(len(y_test)),
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(macro_f1),
        "precision_weighted": float(weighted_precision),
        "recall_weighted": float(weighted_recall),
        "f1_weighted": float(weighted_f1),
        "test_policy": (
            "One final evaluation after model selection using Train+Validation "
            "cross-validation. Do not tune or select models based on these results."
        ),
    }

    metrics_path = OUTPUT_DIR / "test_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report_path = OUTPUT_DIR / "test_classification_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    predictions_path = OUTPUT_DIR / "test_predictions.csv"
    pd.DataFrame(
        {
            "image_path": test_paths,
            "true_label": y_test,
            "predicted_label": predictions,
            "correct": y_test == predictions,
        }
    ).to_csv(predictions_path, index=False)

    per_class_rows = []
    for class_name in classes:
        values = report_dict[str(class_name)]
        per_class_rows.append(
            {
                "class": str(class_name),
                "precision": float(values["precision"]),
                "recall": float(values["recall"]),
                "f1_score": float(values["f1-score"]),
                "support": int(values["support"]),
            }
        )
    per_class_path = OUTPUT_DIR / "per_class_metrics.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)

    cm = confusion_matrix(y_test, predictions, labels=classes)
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
        title="FlowerVision | MobileNetV2 AVG+MAX + RBF SVM | Test Confusion Matrix",
    )
    plt.setp(
        ax.get_xticklabels(),
        rotation=35,
        ha="right",
        rotation_mode="anchor",
    )
    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.tight_layout()
    cm_path = OUTPUT_DIR / "test_confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)

    print("\nFINAL HELD-OUT TEST METRICS")
    print("-" * 45)
    print(f"Test images:       {len(y_test)}")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(report_text)

    print("\nREFERENCE — PREVIOUS RESULTS ON THE SAME TEST SPLIT")
    for name, values in REFERENCE_RESULTS.items():
        print(
            f"{name}: Accuracy={values['accuracy']:.4f} | "
            f"Macro F1={values['macro_f1']:.4f}"
        )

    print("\nSAVED OUTPUTS")
    for path in [
        metrics_path,
        report_path,
        predictions_path,
        per_class_path,
        cm_path,
    ]:
        print(" -", path)

    print("\n[ SUCCESS ] Stage 13 final Test evaluation completed.")
    print("Do not tune further based on this Test result.")


if __name__ == "__main__":
    main()
