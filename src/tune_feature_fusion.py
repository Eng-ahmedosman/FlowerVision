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
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "flower_features.npz"
OUT = ROOT / "models" / "feature_fusion_tuning"
KEYS = ["X_flat", "X_color", "X_hog"]

PCA_DIMS = [128, 256]
C_VALUES = [10.0, 30.0]
GAMMAS = ["scale", 0.001]
WEIGHTS = {
    "equal": {"X_flat": 1.0, "X_color": 1.0, "X_hog": 1.0},
    "less_hog": {"X_flat": 1.0, "X_color": 1.0, "X_hog": 0.5},
    "more_hog": {"X_flat": 1.0, "X_color": 1.0, "X_hog": 1.5},
    "more_pixels": {"X_flat": 1.25, "X_color": 1.0, "X_hog": 1.0},
}


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
    }


def preprocess(arrays, fit_idx, apply_idx, n_components):
    """Fit every scaler/PCA on fit_idx only."""
    scalers = {}
    fit_blocks, apply_blocks = {}, {}

    for key in ["X_flat", "X_color"]:
        scaler = StandardScaler()
        fit_blocks[key] = scaler.fit_transform(arrays[key][fit_idx]).astype(np.float32)
        apply_blocks[key] = scaler.transform(arrays[key][apply_idx]).astype(np.float32)
        scalers[key] = scaler

    hog_scaler = StandardScaler()
    h_fit = hog_scaler.fit_transform(arrays["X_hog"][fit_idx])
    h_apply = hog_scaler.transform(arrays["X_hog"][apply_idx])

    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
    h_fit = pca.fit_transform(h_fit)
    h_apply = pca.transform(h_apply)

    pca_scaler = StandardScaler()
    fit_blocks["X_hog"] = pca_scaler.fit_transform(h_fit).astype(np.float32)
    apply_blocks["X_hog"] = pca_scaler.transform(h_apply).astype(np.float32)

    scalers["X_hog"] = hog_scaler
    scalers["X_hog_pca"] = pca_scaler
    return fit_blocks, apply_blocks, scalers, pca


def compose(blocks, weights):
    parts = []
    for key in KEYS:
        block = blocks[key]
        parts.append((block / np.sqrt(block.shape[1])) * weights[key])
    return np.concatenate(parts, axis=1).astype(np.float32)


def main():
    print("FlowerVision | Stage 7: Feature-Fusion Optimization")
    print("=" * 68)

    if not FEATURES.exists():
        raise FileNotFoundError(f"Missing {FEATURES}. Run src\\extract_features.py first.")

    with np.load(FEATURES, allow_pickle=True) as z:
        needed = {"labels", "splits", *KEYS}
        missing = needed - set(z.files)
        if missing:
            raise ValueError(f"Feature archive missing: {sorted(missing)}")
        labels = z["labels"].astype(str)
        splits = z["splits"].astype(str)
        arrays = {k: z[k].astype(np.float32) for k in KEYS}

    if any(len(arrays[k]) != len(labels) for k in KEYS):
        raise ValueError("Feature arrays and labels have different lengths.")
    if not all(np.isfinite(arrays[k][:5]).all() for k in KEYS):
        raise ValueError("Feature archive contains NaN or infinite values.")

    tr = np.flatnonzero(splits == "train")
    va = np.flatnonzero(splits == "validation")
    trva = np.flatnonzero((splits == "train") | (splits == "validation"))
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("Training or validation split is empty.")
    ytr, yva = labels[tr], labels[va]

    total = len(PCA_DIMS) * len(WEIGHTS) * len(C_VALUES) * len(GAMMAS)
    print(f"Training images: {len(tr)}")
    print(f"Validation images: {len(va)}")
    print(f"Experiments: {total}")
    print(f"HOG dimensions: {arrays['X_hog'].shape[1]} -> {PCA_DIMS}")
    print("Only Training and Validation are used; Test is not loaded.")

    prepared = {}
    for dim in PCA_DIMS:
        if dim >= min(len(tr), arrays["X_hog"].shape[1]):
            raise ValueError(f"Invalid PCA dimension: {dim}")
        print(f"\nPreparing PCA={dim} ...")
        start = time.perf_counter()
        fb, vb, _, _ = preprocess(arrays, tr, va, dim)
        prepared[dim] = (fb, vb)
        print(f"Preprocessing time: {time.perf_counter() - start:.1f}s")

    rows = []
    best_candidate = None
    done = 0

    for dim in PCA_DIMS:
        fit_blocks, val_blocks = prepared[dim]
        for weight_name, weight_values in WEIGHTS.items():
            xtr = compose(fit_blocks, weight_values)
            xva = compose(val_blocks, weight_values)
            for c in C_VALUES:
                for gamma in GAMMAS:
                    done += 1
                    print(
                        f"\n[{done}/{total}] PCA={dim}, weights={weight_name}, "
                        f"C={c}, gamma={gamma}"
                    )
                    clf = SVC(
                        kernel="rbf", C=c, gamma=gamma, class_weight=None,
                        decision_function_shape="ovr",
                    )
                    start = time.perf_counter()
                    clf.fit(xtr, ytr)
                    elapsed = time.perf_counter() - start
                    pred = clf.predict(xva)
                    m = metrics(yva, pred)
                    cid = f"pca{dim}_{weight_name}_C{c}_g{gamma}"
                    current_candidate = {
                        "config_id": cid,
                        "model": clf, "dim": dim, "weight_name": weight_name,
                        "weights": weight_values, "C": c, "gamma": gamma,
                        "metrics": m, "pred": pred, "xtr": xtr, "xva": xva,
                    }
                    if (
                        best_candidate is None
                        or (m["f1_macro"], m["accuracy"])
                        > (
                            best_candidate["metrics"]["f1_macro"],
                            best_candidate["metrics"]["accuracy"],
                        )
                    ):
                        best_candidate = current_candidate

                    rows.append({
                        "config_id": cid, "pca_components": dim,
                        "weight_config": weight_name,
                        "pixel_weight": weight_values["X_flat"],
                        "color_weight": weight_values["X_color"],
                        "hog_weight": weight_values["X_hog"],
                        "C": c, "gamma": str(gamma), "class_weight": "None",
                        **m, "training_seconds": round(elapsed, 3),
                    })
                    print(
                        f"Accuracy={m['accuracy']:.4f} | Macro F1={m['f1_macro']:.4f} "
                        f"| time={elapsed:.1f}s"
                    )

    table = pd.DataFrame(rows).sort_values(
        ["f1_macro", "accuracy"], ascending=[False, False]
    ).reset_index(drop=True)

    # One balanced-class comparison against the best unweighted configuration.
    best = best_candidate
    best_id = str(best["config_id"])
    print("\nTesting class_weight='balanced' on the best configuration ...")
    balanced = SVC(
        kernel="rbf", C=best["C"], gamma=best["gamma"],
        class_weight="balanced", decision_function_shape="ovr",
    )
    start = time.perf_counter()
    balanced.fit(best["xtr"], ytr)
    balanced_time = time.perf_counter() - start
    balanced_pred = balanced.predict(best["xva"])
    balanced_m = metrics(yva, balanced_pred)

    rows_balanced = {
        "config_id": best_id + "_balanced",
        "pca_components": best["dim"], "weight_config": best["weight_name"],
        "pixel_weight": best["weights"]["X_flat"],
        "color_weight": best["weights"]["X_color"],
        "hog_weight": best["weights"]["X_hog"],
        "C": best["C"], "gamma": str(best["gamma"]),
        "class_weight": "balanced", **balanced_m,
        "training_seconds": round(balanced_time, 3),
    }
    table = pd.concat([table, pd.DataFrame([rows_balanced])], ignore_index=True)
    table = table.sort_values(
        ["f1_macro", "accuracy"], ascending=[False, False]
    ).reset_index(drop=True)

    if balanced_m["f1_macro"] > best["metrics"]["f1_macro"]:
        selected_model = balanced
        selected_pred = balanced_pred
        selected_metrics = balanced_m
        class_weight = "balanced"
        print("Balanced class weights improved validation Macro F1.")
    else:
        selected_model = best["model"]
        selected_pred = best["pred"]
        selected_metrics = best["metrics"]
        class_weight = None
        print("Unweighted SVM remains better on validation.")

    dim = best["dim"]
    weight_values = best["weights"]
    c_value, gamma_value = best["C"], best["gamma"]

    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "validation_optimization_results.csv"
    table.to_csv(results_path, index=False)

    baseline_f1 = None
    baseline_csv = ROOT / "models" / "feature_fusion" / "validation_feature_fusion_results.csv"
    if baseline_csv.exists():
        try:
            old = pd.read_csv(baseline_csv)
            row = old[old["experiment"].astype(str) == "Pixels + Color + HOG"]
            if not row.empty:
                baseline_f1 = float(row.iloc[0]["f1_macro"])
        except Exception:
            pass

    print("\nTOP 10 VALIDATION CONFIGURATIONS")
    print(table.head(10).to_string(index=False))
    print("\nSELECTED CONFIGURATION")
    print("PCA components:", dim)
    print("Feature weights:", weight_values)
    print("C:", c_value, "| gamma:", gamma_value, "| class_weight:", class_weight)
    print(f"Validation Accuracy: {selected_metrics['accuracy']:.4f}")
    print(f"Validation Macro F1: {selected_metrics['f1_macro']:.4f}")
    if baseline_f1 is not None:
        print(f"Previous baseline Macro F1: {baseline_f1:.4f}")
        print(f"Difference: {selected_metrics['f1_macro'] - baseline_f1:+.4f}")

    # Refit preprocessing and candidate model on Train+Validation, never Test.
    print("\nRefitting final candidate on Train + Validation ...")
    final_blocks, _, final_scalers, final_pca = preprocess(
        arrays, trva, trva, dim
    )
    xtrva = compose(final_blocks, weight_values)
    final_model = SVC(
        kernel="rbf", C=c_value, gamma=gamma_value,
        class_weight=class_weight, decision_function_shape="ovr",
    )
    final_model.fit(xtrva, labels[trva])

    bundle = {
        "feature_keys": KEYS,
        "scalers": final_scalers,
        "pca": final_pca,
        "pca_components": dim,
        "feature_weights": weight_values,
        "block_weights": {
            "X_flat": float(np.sqrt(arrays["X_flat"].shape[1])),
            "X_color": float(np.sqrt(arrays["X_color"].shape[1])),
            "X_hog": float(np.sqrt(dim)),
        },
        "classifier": final_model,
        "C": c_value, "gamma": gamma_value, "class_weight": class_weight,
        "note": "Candidate model. Preprocessing fitted on Train+Validation; Test untouched.",
    }
    model_path = OUT / "best_tuned_feature_fusion_candidate.joblib"
    joblib.dump(bundle, model_path)

    report_path = OUT / "validation_classification_report.txt"
    report_path.write_text(
        classification_report(yva, selected_pred, zero_division=0),
        encoding="utf-8",
    )

    cm = confusion_matrix(yva, selected_pred, labels=selected_model.classes_)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=selected_model.classes_
    ).plot(ax=ax, xticks_rotation=35, colorbar=False)
    ax.set_title("FlowerVision - Tuned Feature Fusion (Validation)")
    plt.tight_layout()
    cm_path = OUT / "validation_confusion_matrix.png"
    plt.savefig(cm_path, dpi=160)
    plt.close(fig)

    metadata = {
        "stage": "Stage 7 - Feature-Fusion Optimization",
        "algorithm": "SVM (RBF)",
        "pca_components": dim,
        "feature_weights": weight_values,
        "parameters": {
            "C": c_value, "gamma": gamma_value, "class_weight": class_weight,
        },
        "validation_metrics": selected_metrics,
        "previous_baseline_validation_macro_f1": baseline_f1,
        "validation_improvement_over_baseline": (
            None if baseline_f1 is None
            else selected_metrics["f1_macro"] - baseline_f1
        ),
        "test_policy": "Test split was not loaded or evaluated.",
        "warning": (
            "Separate candidate model. Do not replace the current app model until "
            "the app's preprocessing is updated and tested."
        ),
    }
    metadata_path = OUT / "best_tuned_feature_fusion_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSAVED OUTPUTS")
    for p in [results_path, model_path, metadata_path, report_path, cm_path]:
        print(" -", p)
    print("\n[ SUCCESS ] Stage 7 optimization completed.")
    print("Existing model/app files were not overwritten. Test split remains untouched.")


if __name__ == "__main__":
    main()
