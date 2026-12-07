from __future__ import annotations
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from flower_app import read_image, extract_inference_features

FEATURES = ROOT / "data" / "processed" / "flower_features.npz"
MODEL = ROOT / "models" / "feature_fusion" / "best_feature_fusion_svm.joblib"
OUT = ROOT / "models" / "feature_fusion" / "consistency_check"
SAMPLES_PER_CLASS = 5
RTOL, ATOL = 1e-5, 1e-6


def make_input(features, bundle):
    blocks = []
    for key in bundle["feature_keys"]:
        row = np.asarray(features[key], dtype=np.float32).reshape(1, -1)
        scaler = bundle["scalers"][key]
        if row.shape[1] != scaler.n_features_in_:
            raise ValueError(
                f"{key}: expected {scaler.n_features_in_}, got {row.shape[1]}"
            )
        blocks.append(
            scaler.transform(row) / float(bundle["block_weights"][key])
        )
    return np.concatenate(blocks, axis=1).astype(np.float32)


def maxdiff(a, b):
    return float(np.max(np.abs(
        np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    )))


def main():
    print("FlowerVision | Stage 10: GUI Inference Consistency Check")
    print("=" * 68)
    if not FEATURES.exists() or not MODEL.exists():
        raise FileNotFoundError("Feature archive or baseline model bundle is missing.")

    bundle = joblib.load(MODEL)
    with np.load(FEATURES, allow_pickle=True) as z:
        labels = z["labels"].astype(str)
        splits = z["splits"].astype(str)
        paths = z["image_paths"].astype(str)
        selected = []
        for class_name in sorted(np.unique(labels)):
            idx = np.flatnonzero(
                (labels == class_name) & (np.char.lower(splits) == "test")
            )
            selected.extend(idx[:SAMPLES_PER_CLASS].tolist())
        archived = {
            key: z[key][selected].astype(np.float32)
            for key in bundle["feature_keys"]
        }

    clf = bundle["classifier"]
    expected = sum(bundle["scalers"][k].n_features_in_ for k in bundle["feature_keys"])
    print("Model:", MODEL)
    print("Feature keys:", bundle["feature_keys"])
    print("Classifier input dimensions:", clf.n_features_in_)
    print("Sum of feature dimensions:", expected)
    print("Test images selected:", len(selected))
    if clf.n_features_in_ != expected:
        raise ValueError("Classifier input dimension does not match feature blocks.")

    rows = []
    feature_ok_all = input_ok_all = pred_ok_all = score_ok_all = True
    max_errors = {k: 0.0 for k in bundle["feature_keys"]}

    for n, idx in enumerate(selected):
        rel = paths[idx]
        image_path = ROOT / Path(rel)
        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = read_image(str(image_path))
        app_features = extract_inference_features(image)
        archive_features = {
            key: archived[key][n] for key in bundle["feature_keys"]
        }

        feature_ok = True
        feature_errors = {}
        for key in bundle["feature_keys"]:
            a = archive_features[key].reshape(1, -1)
            b = np.asarray(app_features[key], dtype=np.float32).reshape(1, -1)
            if a.shape != b.shape:
                raise ValueError(f"{rel}: shape mismatch for {key}: {a.shape} vs {b.shape}")
            err = maxdiff(a, b)
            max_errors[key] = max(max_errors[key], err)
            feature_errors[key] = err
            feature_ok &= bool(np.allclose(a, b, rtol=RTOL, atol=ATOL))

        x_archive = make_input(archive_features, bundle)
        x_app = make_input(app_features, bundle)
        input_ok = bool(np.allclose(x_archive, x_app, rtol=RTOL, atol=ATOL))
        input_error = maxdiff(x_archive, x_app)

        pred_archive = str(clf.predict(x_archive)[0])
        pred_app = str(clf.predict(x_app)[0])
        pred_ok = pred_archive == pred_app

        score_archive = np.asarray(clf.decision_function(x_archive), dtype=np.float64)
        score_app = np.asarray(clf.decision_function(x_app), dtype=np.float64)
        score_error = maxdiff(score_archive, score_app)
        score_ok = bool(np.allclose(score_archive, score_app, rtol=RTOL, atol=ATOL))

        feature_ok_all &= feature_ok
        input_ok_all &= input_ok
        pred_ok_all &= pred_ok
        score_ok_all &= score_ok

        rows.append({
            "image_path": rel,
            "true_label": labels[idx],
            "archive_prediction": pred_archive,
            "app_prediction": pred_app,
            "feature_vectors_match": feature_ok,
            "model_inputs_match": input_ok,
            "predictions_match": pred_ok,
            "decision_scores_match": score_ok,
            "max_input_difference": input_error,
            "max_decision_score_difference": score_error,
            **{f"max_error_{k}": v for k, v in feature_errors.items()},
        })
        print(
            f"[{n+1:02d}/{len(selected)}] {Path(rel).name}: "
            f"true={labels[idx]} | archive={pred_archive} | app={pred_app} | "
            f"features={'OK' if feature_ok else 'MISMATCH'}"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    result_path = OUT / "inference_consistency_results.csv"
    summary_path = OUT / "inference_consistency_summary.txt"
    pd.DataFrame(rows).to_csv(result_path, index=False)

    summary = [
        f"Images checked: {len(rows)}",
        f"Feature vectors match: {feature_ok_all}",
        f"Model input vectors match: {input_ok_all}",
        f"Predictions match: {pred_ok_all}",
        f"Decision scores match: {score_ok_all}",
        "Maximum feature differences:",
    ]
    summary.extend(f"{k}: {v:.12g}" for k, v in max_errors.items())
    summary.extend([
        "",
        "This checks pipeline consistency, not model accuracy.",
        "No model training, tuning, or model/application modification was performed.",
    ])
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    print("\nCONSISTENCY SUMMARY")
    print("-" * 45)
    print("Feature vectors match:", feature_ok_all)
    print("Model input vectors match:", input_ok_all)
    print("Predictions match:", pred_ok_all)
    print("Decision scores match:", score_ok_all)
    for key, value in max_errors.items():
        print(f"Maximum {key} difference: {value:.12g}")
    print("\nSaved:")
    print(" -", result_path)
    print(" -", summary_path)

    if not all([feature_ok_all, input_ok_all, pred_ok_all, score_ok_all]):
        raise SystemExit("[WARNING] Mismatch detected. Share the output and CSV.")
    print("\n[ SUCCESS ] App inference matches archived-feature inference.")


if __name__ == "__main__":
    main()
