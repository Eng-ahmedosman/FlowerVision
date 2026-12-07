from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = PROJECT_ROOT / "data" / "processed" / "flower_features.npz"
OUTPUT_DIR = PROJECT_ROOT / "models" / "deep_learning"
OUTPUT_PATH = OUTPUT_DIR / "mobilenetv2_features.npz"
METADATA_PATH = OUTPUT_DIR / "mobilenetv2_feature_metadata.json"

BATCH_SIZE = 32
NUM_WORKERS = 0  # Stable on Windows; avoids multiprocessing path issues.


class FlowerImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                return self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Could not read image: {path}") from exc


def main() -> None:
    print("FlowerVision | Stage 11: MobileNetV2 Deep Feature Extraction")
    print("=" * 72)

    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(
            f"Feature archive not found: {ARCHIVE_PATH}\n"
            "Expected the existing Stage 2A archive."
        )

    with np.load(ARCHIVE_PATH, allow_pickle=True) as archive:
        required = {"image_paths", "labels", "splits"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Archive is missing required arrays: {sorted(missing)}")

        raw_paths = archive["image_paths"].astype(str)
        labels = archive["labels"].astype(str)
        splits = archive["splits"].astype(str)

    if not (len(raw_paths) == len(labels) == len(splits)):
        raise RuntimeError("image_paths, labels, and splits are not aligned.")

    image_paths = []
    for raw_path in raw_paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        image_paths.append(path)

    missing_paths = [path for path in image_paths if not path.is_file()]
    if missing_paths:
        preview = "\n".join(str(path) for path in missing_paths[:10])
        raise FileNotFoundError(
            f"{len(missing_paths)} dataset images are missing. First paths:\n{preview}"
        )

    print("Images:", len(image_paths))
    print("Classes:", sorted(set(labels)))
    print("Split counts:", dict(Counter(splits)))
    print("Label counts:", dict(Counter(labels)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print("GPU memory:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")

    weights = MobileNet_V2_Weights.DEFAULT
    transform = weights.transforms()
    dataset = FlowerImageDataset(image_paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = mobilenet_v2(weights=weights).features.to(device).eval()

    gap_batches = []
    avgmax_batches = []
    processed = 0

    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, start=1):
            batch = batch.to(device, non_blocking=(device.type == "cuda"))
            feature_map = model(batch)

            # Global average pooling: 1280 deep features per image.
            gap = F.adaptive_avg_pool2d(feature_map, output_size=1).flatten(1)

            # Combine average and max pooling: 2560 deep features per image.
            gmp = F.adaptive_max_pool2d(feature_map, output_size=1).flatten(1)
            avgmax = torch.cat((gap, gmp), dim=1)

            gap_batches.append(gap.cpu().numpy().astype(np.float32))
            avgmax_batches.append(avgmax.cpu().numpy().astype(np.float32))

            processed += batch.shape[0]
            if batch_number == 1 or processed % 320 == 0 or processed == len(dataset):
                print(f"Processed {processed}/{len(dataset)} images...")

    X_gap = np.concatenate(gap_batches, axis=0)
    X_avgmax = np.concatenate(avgmax_batches, axis=0)

    if not (len(X_gap) == len(X_avgmax) == len(labels)):
        raise RuntimeError("Extracted features are not aligned with labels.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        X_gap=X_gap,
        X_avgmax=X_avgmax,
        labels=labels,
        splits=splits,
        image_paths=raw_paths,
    )

    metadata = {
        "stage": 11,
        "backbone": "MobileNetV2",
        "weights": "MobileNet_V2_Weights.DEFAULT (ImageNet pretrained)",
        "input_transform": str(transform),
        "pooling": {
            "X_gap": "Global average pooling; 1280 features/image",
            "X_avgmax": "Concatenated global average + global max pooling; 2560 features/image",
        },
        "batch_size": BATCH_SIZE,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "images": int(len(labels)),
        "class_names": sorted(set(labels.tolist())),
        "split_counts": {str(k): int(v) for k, v in Counter(splits).items()},
        "note": "Fixed pretrained feature extractor; no model fitting or test-based tuning occurred.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nFEATURE EXTRACTION SUMMARY")
    print("-" * 72)
    print("X_gap:", X_gap.shape)
    print("X_avgmax:", X_avgmax.shape)
    print("Saved features:", OUTPUT_PATH)
    print("Saved metadata:", METADATA_PATH)
    print("\n[ SUCCESS ] Stage 11 completed.")
    print("No original model, source image, or dataset split was modified.")


if __name__ == "__main__":
    main()
