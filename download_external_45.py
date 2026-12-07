from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "flower_photos"
EXTERNAL_DIR = PROJECT_ROOT / "external_test_images"

DATASET = "dnth/25-flowers-vl-enriched"
CONFIG = "default"
SPLIT = "train"
API_BASE = "https://datasets-server.huggingface.co/rows"

TARGET_PER_CLASS = 10  # includes the one external image already in each folder
PAGE_SIZE = 100         # Hugging Face Dataset Viewer maximum
PHASH_DUPLICATE_DISTANCE = 3

LABEL_MAP = {
    "daisy": "daisy",
    "dandelion": "dandelion",
    "rose": "roses",
    "roses": "roses",
    "sunflower": "sunflowers",
    "sunflowers": "sunflowers",
    "tulip": "tulips",
    "tulips": "tulips",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def request_bytes(url: str, referer: str | None = None) -> bytes:
    headers = {
        "User-Agent": "FlowerVision-Educational-External-Test/1.0",
    }
    if referer:
        headers["Referer"] = referer

    last_error = None
    for attempt in range(3):
        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=40) as response:
                return response.read()
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Request failed after 3 attempts: {last_error}")


def phash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))
    low = dct[:8, :8].flatten()
    median = np.median(low[1:])  # exclude the DC coefficient
    bits = low > median
    return int.from_bytes(np.packbits(bits).tobytes(), byteorder="big")


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def read_image_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )


def build_existing_reference():
    exact_hashes: set[str] = set()
    perceptual_hashes: list[int] = []

    reference_files = list_images(RAW_DIR) + list_images(EXTERNAL_DIR)
    print(f"Checking existing images for duplicates: {len(reference_files)} files")

    for index, path in enumerate(reference_files, start=1):
        try:
            raw = path.read_bytes()
            exact_hashes.add(hashlib.sha256(raw).hexdigest())
            image = read_image_bytes(raw)
            if image is not None:
                perceptual_hashes.append(phash(image))
        except Exception:
            continue

        if index % 500 == 0:
            print(f"  Checked {index}/{len(reference_files)}")

    return exact_hashes, perceptual_hashes


def get_rows(offset: int) -> dict:
    query = urlencode(
        {
            "dataset": DATASET,
            "config": CONFIG,
            "split": SPLIT,
            "offset": offset,
            "length": PAGE_SIZE,
        }
    )
    url = f"{API_BASE}?{query}"
    raw = request_bytes(url)
    return json.loads(raw.decode("utf-8"))


def current_class_count(class_name: str) -> int:
    folder = EXTERNAL_DIR / class_name
    return len(list_images(folder))


def main() -> None:
    print("FlowerVision | External Test Images Downloader")
    print("=" * 66)
    print("Source dataset:", DATASET)
    print("Destination:", EXTERNAL_DIR)
    print(f"Target: {TARGET_PER_CLASS} images per class, including existing images")
    print("No training files will be modified.")
    print()

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Original dataset folder not found: {RAW_DIR}")
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)

    class_names = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
    counts = {name: current_class_count(name) for name in class_names}
    for name in class_names:
        (EXTERNAL_DIR / name).mkdir(parents=True, exist_ok=True)
        print(f"{name:12s}: {counts[name]}/{TARGET_PER_CLASS}")

    if all(counts[name] >= TARGET_PER_CLASS for name in class_names):
        print("\nAll five folders already contain at least 10 images. Nothing to download.")
        return

    exact_hashes, perceptual_hashes = build_existing_reference()
    seen_source_urls: set[str] = set()
    downloaded_records: list[dict] = []

    total_rows = None
    offset = 0
    downloaded = 0
    skipped_issues = 0
    skipped_duplicates = 0
    failed_downloads = 0

    while True:
        if all(counts[name] >= TARGET_PER_CLASS for name in class_names):
            break

        print(f"\nReading source rows at offset {offset} ...")
        try:
            page = get_rows(offset)
        except Exception as exc:
            print(f"[ERROR] Could not read dataset rows: {exc}")
            print("You can rerun this script later; successfully downloaded images are kept.")
            break

        if total_rows is None:
            total_rows = int(page.get("num_rows_total", 0))
            print(f"Source dataset rows: {total_rows}")

        rows = page.get("rows", [])
        if not rows:
            break

        for item in rows:
            row_index = item.get("row_idx")
            row = item.get("row", {})

            raw_label = str(row.get("label", "")).strip().lower()
            class_name = LABEL_MAP.get(raw_label)
            if class_name is None or counts[class_name] >= TARGET_PER_CLASS:
                continue

            # Exclude rows flagged for duplicates, blur, darkness, mislabels, outliers, etc.
            issues = row.get("issues")
            if issues not in (None, [], {}):
                skipped_issues += 1
                continue

            image_url = str(row.get("image_uri", "")).strip()
            if not image_url.startswith("https://") or image_url in seen_source_urls:
                continue
            seen_source_urls.add(image_url)

            print(f"  {class_name}: downloading source row {row_index} ...")
            try:
                image_bytes = request_bytes(
                    image_url,
                    referer="https://huggingface.co/datasets/" + DATASET,
                )
                image = read_image_bytes(image_bytes)
                if image is None or image.size == 0:
                    raise ValueError("Downloaded content is not a readable image.")

                sha = hashlib.sha256(image_bytes).hexdigest()
                if sha in exact_hashes:
                    skipped_duplicates += 1
                    print("    SKIP: exact duplicate of an existing image.")
                    continue

                candidate_hash = phash(image)
                if any(
                    hamming_distance(candidate_hash, old_hash)
                    <= PHASH_DUPLICATE_DISTANCE
                    for old_hash in perceptual_hashes
                ):
                    skipped_duplicates += 1
                    print("    SKIP: near-duplicate of an existing image.")
                    continue

                next_number = counts[class_name] + 1
                destination = (
                    EXTERNAL_DIR
                    / class_name
                    / f"{class_name}_external_{next_number:02d}.jpg"
                )

                # Save as JPEG after decoding, so every downloaded image is verified.
                ok, encoded = cv2.imencode(
                    ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 94]
                )
                if not ok:
                    raise ValueError("Could not encode downloaded image as JPEG.")

                destination.write_bytes(encoded.tobytes())

                exact_hashes.add(sha)
                perceptual_hashes.append(candidate_hash)
                counts[class_name] += 1
                downloaded += 1

                downloaded_records.append(
                    {
                        "class": class_name,
                        "filename": destination.name,
                        "source_dataset": DATASET,
                        "source_row": row_index,
                        "source_image_url": image_url,
                        "source_dataset_page": (
                            "https://huggingface.co/datasets/" + DATASET
                        ),
                        "license_status": "No license declared on dataset card; local evaluation only.",
                    }
                )

                print(
                    f"    OK: {destination.name} "
                    f"({image.shape[1]}x{image.shape[0]}) "
                    f"[{counts[class_name]}/{TARGET_PER_CLASS}]"
                )

            except Exception as exc:
                failed_downloads += 1
                print(f"    FAILED: {exc}")

            time.sleep(0.15)

            if all(counts[name] >= TARGET_PER_CLASS for name in class_names):
                break

        offset += len(rows)
        if total_rows is not None and offset >= total_rows:
            break

    # Append only newly downloaded records to a source register.
    source_csv = EXTERNAL_DIR / "SOURCES_45_ADDITIONAL.csv"
    write_header = not source_csv.exists()
    if downloaded_records:
        with source_csv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(downloaded_records[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(downloaded_records)

    note_path = EXTERNAL_DIR / "SOURCE_NOTE.txt"
    note_path.write_text(
        "Additional external images were selected from the public Hugging Face "
        "dataset page:\n"
        f"https://huggingface.co/datasets/{DATASET}\n\n"
        "Rows with non-empty quality issue flags were excluded. Images were "
        "checked against the local original dataset and existing external images "
        "using exact SHA-256 and perceptual-hash comparisons before saving.\n\n"
        "IMPORTANT: The dataset card does not declare an image license. These "
        "files are intended for local academic evaluation only. Do not redistribute "
        "or publish the downloaded photos unless you independently verify the "
        "rights and attribution for each image.\n",
        encoding="utf-8",
    )

    print("\nDOWNLOAD SUMMARY")
    print("-" * 48)
    print("New images downloaded:", downloaded)
    print("Rows skipped due to quality flags:", skipped_issues)
    print("Duplicates skipped:", skipped_duplicates)
    print("Download/read failures:", failed_downloads)
    print("\nFINAL FOLDER COUNTS")
    for name in class_names:
        print(f"{name:12s}: {counts[name]}/{TARGET_PER_CLASS}")

    if all(counts[name] >= TARGET_PER_CLASS for name in class_names):
        print("\nSUCCESS: Each class now has at least 10 images.")
    else:
        print(
            "\nINCOMPLETE: Some classes still need images. "
            "Rerun this script; existing downloaded files will be retained."
        )

    print("\nSource register:", source_csv)
    print("Source note:", note_path)
    print("\nThe model and training dataset were not changed.")


if __name__ == "__main__":
    main()
