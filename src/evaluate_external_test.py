from __future__ import annotations

from pathlib import Path
import json

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    ConfusionMatrixDisplay,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "feature_fusion"
    / "best_feature_fusion_svm.joblib"
)
EXTERNAL_DIR = PROJECT_ROOT / "external_test_images"
OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "feature_fusion"
    / "external_test"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_image(image_path: Path) -> np.ndarray:
    """Read an image safely, including paths with non-ASCII characters."""
    raw = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return image


def extract_inference_features(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Keep inference preprocessing identical to flower_app.py / training:
    128x128 BGR image; 32x32 flattened pixels; 16-bin BGR histograms;
    HOG with 9 orientations, 8x8 cells, 2x2 blocks and L2-Hys.
    """
    image_128 = cv2.resize(
        image_bgr, (128, 128), interpolation=cv2.INTER_AREA
    )

    image_32 = cv2.resize(
        image_128, (32, 32), interpolation=cv2.INTER_AREA
    )
    x_flat = image_32.astype(np.float32).flatten() / 255.0

    color_parts = []
    for channel in range(3):
        hist = cv2.calcHist(
            [image_128], [channel], None, [16], [0, 256]
        )
        hist = cv2.normalize(hist, hist).flatten()
        color_parts.append(hist.astype(np.float32))
    x_color = np.concatenate(color_parts).astype(np.float32)

    gray = cv2.cvtColor(image_128, cv2.COLOR_BGR2GRAY)
    x_hog = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return {
        "X_flat": x_flat,
        "X_color": x_color,
        "X_hog": x_hog,
    }


def transform_one_image(
    image_bgr: np.ndarray,
    bundle: dict,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Apply the saved scalers and feature-block weights exactly as the app does."""
    features = extract_inference_features(image_bgr)
    transformed_blocks = []

    for key in bundle["feature_keys"]:
        if key not in features:
            raise ValueError(f"No feature extractor available for model block: {key}")

        row = features[key].reshape(1, -1)
        scaler = bundle["scalers"][key]
        expected_size = int(scaler.n_features_in_)

        if row.shape[1] != expected_size:
            raise ValueError(
                f"Feature-size mismatch for {key}: expected {expected_size}, "
                f"got {row.shape[1]}."
            )

        scaled = scaler.transform(row)
        weight = float(bundle["block_weights"][key])
        transformed_blocks.append(scaled / weight)

    combined = np.concatenate(transformed_blocks, axis=1).astype(np.float32)
    return combined, features


def main() -> None:
    print("FlowerVision | External Image Evaluation")
    print("=" * 66)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Run src\\feature_fusion.py first."
        )
    if not EXTERNAL_DIR.exists():
        raise FileNotFoundError(
            f"External image folder not found: {EXTERNAL_DIR}"
        )

    bundle = joblib.load(MODEL_PATH)
    required_keys = {"feature_keys", "scalers", "block_weights", "classifier"}
    missing = required_keys - set(bundle)
    if missing:
        raise ValueError(f"Saved model is missing bundle keys: {sorted(missing)}")

    classifier = bundle["classifier"]
    model_classes = [str(value) for value in classifier.classes_]
    class_lookup = {value.lower(): value for value in model_classes}

    # Each subfolder name is treated as the ground-truth label.
    class_folders = sorted(
        [path for path in EXTERNAL_DIR.iterdir() if path.is_dir()],
        key=lambda path: path.name.lower(),
    )
    if not class_folders:
        raise FileNotFoundError(
            "No class folders found. Expected daisy, dandelion, roses, "
            "sunflowers and tulips inside external_test_images."
        )

    rows = []
    skipped = []

    print("Model feature blocks:", bundle["feature_keys"])
    print("Model classes:", model_classes)
    print("External folder:", EXTERNAL_DIR)
    print()

    for class_folder in class_folders:
        folder_label = class_folder.name.strip().lower()
        if folder_label not in class_lookup:
            print(f"[SKIP] Unknown class folder: {class_folder.name}")
            continue

        true_label = class_lookup[folder_label]
        image_files = sorted(
            [
                path for path in class_folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: path.name.lower(),
        )

        if not image_files:
            print(f"[WARNING] No supported images in: {class_folder.name}")
            continue

        for image_path in image_files:
            try:
                image = read_image(image_path)
                X_one, _ = transform_one_image(image, bundle)

                prediction = str(classifier.predict(X_one)[0])
                decision_scores = np.asarray(
                    classifier.decision_function(X_one)
                )

                row = {
                    "image": image_path.name,
                    "image_path": str(image_path.relative_to(PROJECT_ROOT)),
                    "true_label": true_label,
                    "predicted_label": prediction,
                    "correct": prediction == true_label,
                }

                # For this multiclass SVM, sklearn's default OVR decision
                # scores are one score per class. Keep them explicitly labeled
                # as raw decision scores, not probabilities/confidence.
                if decision_scores.ndim == 2 and decision_scores.shape[1] == len(model_classes):
                    score_values = decision_scores[0]
                    for class_name, score in zip(model_classes, score_values):
                        row[f"decision_score_{class_name}"] = float(score)
                else:
                    row["decision_scores_note"] = (
                        "Decision-score shape differs from class count; "
                        "scores omitted from per-class columns."
                    )

                rows.append(row)
                result_text = "CORRECT" if prediction == true_label else "WRONG"
                print(
                    f"{image_path.name}: true={true_label} | "
                    f"predicted={prediction} | {result_text}"
                )

            except Exception as exc:
                skipped.append((str(image_path), str(exc)))
                print(f"[ERROR] {image_path.name}: {exc}")

    if not rows:
        raise RuntimeError(
            "No external images were evaluated. Check the folder structure "
            "and image files."
        )

    results = pd.DataFrame(rows)
    y_true = results["true_label"].astype(str)
    y_pred = results["predicted_label"].astype(str)
    labels = model_classes

    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    metrics = {
        "evaluation": "external_inference_only",
        "number_of_images_evaluated": int(len(results)),
        "number_correct": int(results["correct"].sum()),
        "number_incorrect": int((~results["correct"]).sum()),
        "accuracy": accuracy,
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(macro_f1),
        "model": "SVM (RBF) with feature fusion",
        "feature_keys": list(bundle["feature_keys"]),
        "model_classes": model_classes,
        "skipped_images": skipped,
        "important_note": (
            "Ground-truth labels are inferred from external_test_images "
            "subfolder names. Verify every image's actual flower class. "
            "This is a small exploratory external check, not a reliable "
            "estimate of generalization performance."
        ),
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIR / "external_test_predictions.csv"
    metrics_path = OUTPUT_DIR / "external_test_metrics.json"
    report_path = OUTPUT_DIR / "external_test_classification_report.txt"
    cm_path = OUTPUT_DIR / "external_test_confusion_matrix.png"

    results.to_csv(results_path, index=False)
    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    report_path.write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels,
    )
    display.plot(ax=ax, xticks_rotation=30, colorbar=False)
    ax.set_title("FlowerVision - External Image Evaluation")
    plt.tight_layout()
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)

    print("\nEXTERNAL TEST SUMMARY")
    print("-" * 48)
    print(f"Images evaluated: {len(results)}")
    print(f"Correct:          {int(results['correct'].sum())}")
    print(f"Incorrect:        {int((~results['correct']).sum())}")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Macro Precision:  {float(precision):.4f}")
    print(f"Macro Recall:     {float(recall):.4f}")
    print(f"Macro F1:         {float(macro_f1):.4f}")

    print("\nCLASSIFICATION REPORT")
    print(report)

    if skipped:
        print("\nSKIPPED / FAILED IMAGES")
        for image_path, error in skipped:
            print(f"- {image_path}: {error}")

    print("\nSAVED OUTPUTS")
    print(" -", results_path)
    print(" -", metrics_path)
    print(" -", report_path)
    print(" -", cm_path)

    print(
        "\nNOTE: This external folder currently contains only a few images. "
        "Treat the metrics as a demonstration, not as a statistically "
        "reliable estimate of model performance."
    )
    print("\n[ SUCCESS ] External evaluation completed.")


if __name__ == "__main__":
    main()
