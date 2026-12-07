from __future__ import annotations

from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.feature import hog


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "flower_dataset_manifest.csv"
OUTPUT_PATH = PROCESSED_DIR / "flower_features.npz"

IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
PIXEL_FEATURE_SIZE = (32, 32)  # Compact flattened-pixel baseline
HISTOGRAM_BINS = 16


def extract_color_histogram(image: np.ndarray, bins: int = HISTOGRAM_BINS) -> np.ndarray:
    """Section 5 method: normalized 16-bin histogram for each BGR channel."""
    values = []

    for channel in range(3):
        hist = cv2.calcHist([image], [channel], None, [bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        values.extend(hist)

    return np.asarray(values, dtype=np.float32)


def extract_shape_features(image: np.ndarray) -> np.ndarray:
    """
    Section 5 method: estimate five image-level contour features.
    These may describe leaves/background rather than the flower itself.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 40, 120)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return np.zeros(5, dtype=np.float32)

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    x, y, width, height = cv2.boundingRect(contour)

    aspect_ratio = width / height if height else 0.0
    extent = area / (width * height) if width * height else 0.0

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area else 0.0

    return np.asarray(
        [area, perimeter, aspect_ratio, extent, solidity],
        dtype=np.float32,
    )


def extract_hog_features(image: np.ndarray) -> np.ndarray:
    """Section 5 HOG settings: 9 orientations, 8x8 cells, 2x2 blocks."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    vector = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    return vector.astype(np.float32)


def main() -> None:
    print("FlowerVision | Stage 2A: Feature Extraction")
    print("-" * 55)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {MANIFEST_PATH}. Run Stage 1 first."
        )

    manifest = pd.read_csv(MANIFEST_PATH)
    required_columns = {"image_path", "label", "label_id", "split"}
    missing = required_columns - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    pixel_features = []
    color_features = []
    shape_features = []
    hog_features = []
    skipped = []

    total = len(manifest)

    for row_number, row in manifest.iterrows():
        image_path = PROJECT_ROOT / str(row["image_path"])
        image = cv2.imread(str(image_path))

        if image is None:
            skipped.append(str(image_path))
            continue

        # Keep the same 128x128 image dimensions used in Stage 1
        # and in the executable Section 5 practical code.
        image = cv2.resize(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        # Section 5 describes 32x32 for flattened pixels, although its
        # executable resize cell sets 128x128. We use 32x32 only for the
        # flattened-pixel baseline to keep Logistic Regression practical.
        small_image = cv2.resize(
            image,
            PIXEL_FEATURE_SIZE,
            interpolation=cv2.INTER_AREA,
        )
        pixel_vector = small_image.astype(np.float32).flatten() / 255.0

        pixel_features.append(pixel_vector)
        color_features.append(extract_color_histogram(image))
        shape_features.append(extract_shape_features(image))
        hog_features.append(extract_hog_features(image))

        if (len(pixel_features) % 250 == 0) or (row_number + 1 == total):
            print(f"Processed {row_number + 1}/{total} manifest rows...")

    if skipped:
        print(f"\n[WARNING] Skipped {len(skipped)} unreadable/missing images.")
        for path in skipped[:10]:
            print(" -", path)

    if not pixel_features:
        raise RuntimeError("No images were processed. Check the dataset paths.")

    # Keep labels and split names aligned with successfully processed images.
    valid_mask = manifest["image_path"].apply(
        lambda rel: (PROJECT_ROOT / str(rel)).exists()
    ).to_numpy()

    valid_manifest = manifest.loc[valid_mask].reset_index(drop=True)

    X_flat = np.asarray(pixel_features, dtype=np.float32)
    X_color = np.asarray(color_features, dtype=np.float32)
    X_shape = np.asarray(shape_features, dtype=np.float32)
    X_hog = np.asarray(hog_features, dtype=np.float32)

    labels = valid_manifest["label"].astype(str).to_numpy()
    label_ids = valid_manifest["label_id"].to_numpy(dtype=np.int64)
    splits = valid_manifest["split"].astype(str).to_numpy()
    image_paths = valid_manifest["image_path"].astype(str).to_numpy()

    if not (
        len(X_flat) == len(X_color) == len(X_shape) == len(X_hog)
        == len(labels) == len(splits)
    ):
        raise RuntimeError("Feature arrays and labels are not aligned.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        X_flat=X_flat,
        X_color=X_color,
        X_shape=X_shape,
        X_hog=X_hog,
        labels=labels,
        label_ids=label_ids,
        splits=splits,
        image_paths=image_paths,
    )

    summary = pd.DataFrame(
        [
            {"representation": "Flattened pixels (32x32)", "features_per_image": X_flat.shape[1]},
            {"representation": "Color histogram (16 bins x 3 channels)", "features_per_image": X_color.shape[1]},
            {"representation": "Shape features", "features_per_image": X_shape.shape[1]},
            {"representation": "HOG", "features_per_image": X_hog.shape[1]},
        ]
    )
    summary_path = PROCESSED_DIR / "feature_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nFEATURE EXTRACTION SUMMARY")
    print("-" * 55)
    print("Images processed:", len(labels))
    print("Flattened pixels:", X_flat.shape)
    print("Color histogram:", X_color.shape)
    print("Shape features:", X_shape.shape)
    print("HOG:", X_hog.shape)
    print("\nSaved feature archive:", OUTPUT_PATH)
    print("Saved feature summary:", summary_path)
    print("\n[ SUCCESS ] Stage 2A completed.")


if __name__ == "__main__":
    main()
