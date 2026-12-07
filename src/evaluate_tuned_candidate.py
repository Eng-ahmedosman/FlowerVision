from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "data" / "processed" / "flower_features.npz"
MODEL = ROOT / "models" / "feature_fusion_tuning" / "best_tuned_feature_fusion_candidate.joblib"
OUT = ROOT / "models" / "feature_fusion_tuning" / "final_test"
KEYS = ["X_flat", "X_color", "X_hog"]

def main():
    print("FlowerVision | Stage 8: Final Tuned Candidate Test")
    if not NPZ.exists() or not MODEL.exists():
        raise FileNotFoundError("Missing feature archive or tuned candidate model.")

    bundle = joblib.load(MODEL)
    with np.load(NPZ, allow_pickle=True) as z:
        labels = z["labels"].astype(str)
        splits = z["splits"].astype(str)
        idx = np.flatnonzero(np.char.lower(splits) == "test")
        if not len(idx):
            raise ValueError("No test rows found.")
        raw = {k: z[k][idx].astype(np.float32) for k in KEYS}

    sc = bundle["scalers"]
    blocks = {
        "X_flat": sc["X_flat"].transform(raw["X_flat"]),
        "X_color": sc["X_color"].transform(raw["X_color"]),
    }
    h = sc["X_hog"].transform(raw["X_hog"])
    h = bundle["pca"].transform(h)
    blocks["X_hog"] = sc["X_hog_pca"].transform(h)

    weights = bundle["feature_weights"]
    X = np.concatenate([
        (blocks[k] / np.sqrt(blocks[k].shape[1])) * float(weights[k])
        for k in KEYS
    ], axis=1).astype(np.float32)

    y = labels[idx]
    pred = bundle["classifier"].predict(X).astype(str)
    classes = [str(c) for c in bundle["classifier"].classes_]
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    metrics = {
        "test_images": int(len(idx)),
        "correct": int(np.sum(y == pred)),
        "incorrect": int(np.sum(y != pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "pca_components": int(bundle["pca_components"]),
        "feature_weights": weights,
        "C": float(bundle["C"]),
        "gamma": bundle["gamma"],
        "class_weight": bundle["class_weight"],
        "test_policy": "Candidate selected using Training/Validation only; evaluated once on held-out Test."
    }
    report = classification_report(y, pred, labels=classes, target_names=classes, zero_division=0)
    cm = confusion_matrix(y, pred, labels=classes)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"true_label": y, "predicted_label": pred, "correct": y == pred}).to_csv(OUT / "tuned_candidate_test_predictions.csv", index=False)
    (OUT / "tuned_candidate_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT / "tuned_candidate_test_classification_report.txt").write_text(report, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes).plot(ax=ax, xticks_rotation=35, colorbar=False)
    ax.set_title("FlowerVision - Tuned Candidate (Held-out Test)")
    plt.tight_layout()
    fig.savefig(OUT / "tuned_candidate_test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    print(f"Test images: {len(idx)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['precision_macro']:.4f}")
    print(f"Macro Recall: {metrics['recall_macro']:.4f}")
    print(f"Macro F1: {metrics['f1_macro']:.4f}")
    print("\nClassification report:\n")
    print(report)

    baseline_path = ROOT / "models" / "feature_fusion" / "final_test_metrics.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        print("Previous baseline test metrics (same test split):")
        for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            if key in baseline:
                print(f"{key}: {float(baseline[key]):.4f}")
        print("Do not tune further based on these Test results.")

    print("\nSaved outputs:")
    for name in ("tuned_candidate_test_predictions.csv", "tuned_candidate_test_metrics.json", "tuned_candidate_test_classification_report.txt", "tuned_candidate_test_confusion_matrix.png"):
        print(" -", OUT / name)
    print("\n[ SUCCESS ] Tuned candidate test evaluation completed.")

if __name__ == "__main__":
    main()
