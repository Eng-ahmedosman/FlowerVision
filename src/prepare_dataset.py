from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


# -----------------------------
# FlowerVision - Stage 1
# Dataset download and preparation
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DATASET_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "example_images/flower_photos.tgz"
)
ARCHIVE_PATH = RAW_DIR / "flower_photos.tgz"
DATASET_DIR = RAW_DIR / "flower_photos"

CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

SEED = 42
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128


def safe_extract_tar(archive: tarfile.TarFile, destination: Path) -> None:
    """Extract a tar archive after checking that members stay in destination."""
    destination = destination.resolve()

    for member in archive.getmembers():
        member_path = (destination / member.name).resolve()
        if destination not in member_path.parents and member_path != destination:
            raise RuntimeError(f"Unsafe path in archive: {member.name}")

    archive.extractall(path=destination)


def download_dataset() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if DATASET_DIR.exists():
        print(f"[OK] Dataset already exists: {DATASET_DIR}")
        return

    if not ARCHIVE_PATH.exists():
        print("[INFO] Downloading flower_photos dataset...")
        print("This may take a few minutes depending on your internet connection.")
        urllib.request.urlretrieve(DATASET_URL, ARCHIVE_PATH)
        print(f"[OK] Downloaded archive: {ARCHIVE_PATH}")

    print("[INFO] Extracting dataset...")
    with tarfile.open(ARCHIVE_PATH, "r:gz") as archive:
        safe_extract_tar(archive, RAW_DIR)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            "Dataset folder was not found after extraction. "
            "Please check the downloaded archive."
        )

    print(f"[OK] Dataset extracted to: {DATASET_DIR}")


def collect_image_records() -> list[dict]:
    records = []
    unreadable_count = 0

    for label_id, class_name in enumerate(CLASS_NAMES):
        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                unreadable_count += 1
                continue

            # Match the 128x128 image size used in the Section 5 practical.
            resized = cv2.resize(
                image,
                (IMAGE_WIDTH, IMAGE_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )

            records.append(
                {
                    "image_path": str(image_path.relative_to(PROJECT_ROOT)),
                    "label": class_name,
                    "label_id": label_id,
                    "height": resized.shape[0],
                    "width": resized.shape[1],
                    "channels": resized.shape[2],
                }
            )

    if not records:
        raise RuntimeError("No readable images were found in the dataset.")

    print(f"[INFO] Unreadable images skipped: {unreadable_count}")
    return records


def create_splits(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    indices = df.index.to_numpy()
    labels = df["label_id"].to_numpy()

    train_val_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )

    train_indices, val_indices = train_test_split(
        train_val_indices,
        test_size=0.20,
        random_state=SEED,
        stratify=df.loc[train_val_indices, "label_id"].to_numpy(),
    )

    split_by_index = {}
    for index in train_indices:
        split_by_index[int(index)] = "train"
    for index in val_indices:
        split_by_index[int(index)] = "validation"
    for index in test_indices:
        split_by_index[int(index)] = "test"

    df["split"] = [split_by_index[int(index)] for index in df.index]
    return df


def save_outputs(df: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = PROCESSED_DIR / "flower_dataset_manifest.csv"
    df.to_csv(manifest_path, index=False)

    mapping = pd.DataFrame(
        {
            "label_id": list(range(len(CLASS_NAMES))),
            "class_name": CLASS_NAMES,
        }
    )
    mapping_path = PROCESSED_DIR / "class_mapping.csv"
    mapping.to_csv(mapping_path, index=False)

    counts = (
        df.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASS_NAMES, fill_value=0)
    )
    counts_path = PROCESSED_DIR / "split_class_counts.csv"
    counts.to_csv(counts_path)

    ax = counts.plot(kind="bar", figsize=(10, 5))
    ax.set_title("FlowerVision - Class Distribution")
    ax.set_xlabel("Dataset split")
    ax.set_ylabel("Number of images")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    chart_path = PROCESSED_DIR / "class_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    print("\n[OK] Saved output files:")
    print(f" - {manifest_path}")
    print(f" - {mapping_path}")
    print(f" - {counts_path}")
    print(f" - {chart_path}")


def print_summary(df: pd.DataFrame) -> None:
    print("\n========== DATASET SUMMARY ==========")
    print(f"Total readable images: {len(df)}")
    print(f"Image size: {IMAGE_WIDTH} x {IMAGE_HEIGHT}")
    print(f"Classes: {', '.join(CLASS_NAMES)}")

    class_counts = Counter(df["label"])
    print("\nImages per class:")
    for class_name in CLASS_NAMES:
        print(f" - {class_name:12s}: {class_counts.get(class_name, 0)}")

    print("\nImages per split:")
    print(df["split"].value_counts().reindex(
        ["train", "validation", "test"], fill_value=0
    ))

    print("\nClass distribution by split:")
    print(
        df.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASS_NAMES, fill_value=0)
    )
    print("=====================================\n")


def show_sample_images() -> None:
    fig, axes = plt.subplots(len(CLASS_NAMES), 4, figsize=(12, 3 * len(CLASS_NAMES)))

    for row, class_name in enumerate(CLASS_NAMES):
        class_dir = DATASET_DIR / class_name
        image_paths = [
            p for p in sorted(class_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ][:4]

        for col, image_path in enumerate(image_paths):
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                axes[row, col].axis("off")
                continue

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            axes[row, col].imshow(image_rgb)
            axes[row, col].set_title(class_name)
            axes[row, col].axis("off")

        for col in range(len(image_paths), 4):
            axes[row, col].axis("off")

    plt.suptitle("FlowerVision - Sample Images", fontsize=16)
    plt.tight_layout()
    plt.show()


def main() -> None:
    print("🌸 FlowerVision | Stage 1: Dataset Preparation\n")
    download_dataset()

    records = collect_image_records()
    manifest = create_splits(records)

    save_outputs(manifest)
    print_summary(manifest)
    show_sample_images()

    print("[SUCCESS] Stage 1 completed.")
    print("Next: Feature Extraction + Logistic Regression baseline.")


if __name__ == "__main__":
    main()
