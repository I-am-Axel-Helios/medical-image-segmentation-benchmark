from pathlib import Path
from collections import Counter
import hashlib

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "Kvasir-SEG"
RESULTS_DIR = PROJECT_ROOT / "results"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MASK_THRESHOLD = 127


def compute_image_hash(image):
    hasher = hashlib.sha256()
    hasher.update(str(image.shape).encode())
    hasher.update(image.tobytes())
    return hasher.hexdigest()


def explore_dataset():
    images_dir = DATASET_DIR / "images"
    masks_dir = DATASET_DIR / "masks"

    image_paths = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in VALID_EXTENSIONS)
    mask_paths = {path.stem: path for path in masks_dir.iterdir() if path.suffix.lower() in VALID_EXTENSIONS}

    records = []
    issues = []
    mask_values = set()

    for image_path in tqdm(image_paths, desc="Exploring dataset"):
        mask_path = mask_paths.get(image_path.stem)

        if mask_path is None:
            issues.append({"image_id": image_path.stem, "issue": "Missing mask"})
            continue

        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            issues.append({"image_id": image_path.stem, "issue": "Unreadable image or mask"})
            continue

        height, width = image.shape[:2]

        if mask.shape != (height, width):
            issues.append({"image_id": image_path.stem, "issue": "Dimension mismatch"})
            continue

        mask_values.update(np.unique(mask).tolist())

        binary_mask = (mask > MASK_THRESHOLD).astype(np.uint8)

        positive_pixels = int(binary_mask.sum())
        total_pixels = height * width
        positive_ratio = positive_pixels / total_pixels

        num_labels, _ = cv2.connectedComponents(binary_mask, connectivity=8)

        records.append({
            "image_id": image_path.stem,
            "image_filename": image_path.name,
            "mask_filename": mask_path.name,
            "height": height,
            "width": width,
            "total_pixels": total_pixels,
            "positive_pixels": positive_pixels,
            "negative_pixels": total_pixels - positive_pixels,
            "positive_ratio": positive_ratio,
            "empty_mask": positive_pixels == 0,
            "full_mask": positive_pixels == total_pixels,
            "connected_components": num_labels - 1,
            "image_hash": compute_image_hash(image)
        })

    dataframe = pd.DataFrame(records)
    issues_df = pd.DataFrame(issues, columns=["image_id", "issue"])

    return dataframe, issues_df, mask_values


def print_summary(dataframe, issues_df, mask_values):
    if dataframe.empty:
        raise ValueError("No valid image-mask pairs found.")

    duplicate_counts = Counter(dataframe["image_hash"])
    duplicate_groups = sum(count > 1 for count in duplicate_counts.values())
    duplicate_images = sum(count -1 for count in duplicate_counts.values() if count > 1)

    total_positive = dataframe["positive_pixels"].sum()
    total_pixels = dataframe["total_pixels"].sum()

    print("\n" + "=" * 60)
    print("KVASIR-SEG DATASET SUMMARY")
    print("=" * 60)

    print(f"Valid pairs: {len(dataframe)}")
    print(f"Detected issues: {len(issues_df)}")
    print(f"Empty masks: {dataframe['empty_mask'].sum()}")
    print(f"Full masks: {dataframe['full_mask'].sum()}")
    print(f"Exact duplicate groups: {duplicate_groups}")
    print(f"Redundant duplicate images: {duplicate_images}")

    print("\nImage dimensions:")
    print(dataframe[["height", "width"]].describe().round(2))

    print("\nPositive pixel ratio (%):")
    print((dataframe["positive_ratio"] * 100).describe().round(2))

    print(f"\nGlobal positive pixel ratio: {100 * total_positive / total_pixels:.2f}%")
    print(f"Global negative pixel ratio: {100 * (1 - total_positive / total_pixels):.2f}%")

    print("\nConnected components:")
    print(dataframe["connected_components"].describe().round(2))

    print(f"\nNumber of distinct raw mask values: {len(mask_values)}")
    print(f"Minimum raw mask value: {min(mask_values)}")
    print(f"Maximum raw mask value: {max(mask_values)}")
    print(f"Raw mask values: {sorted(mask_values)}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataframe, issues_df, mask_values = explore_dataset()

    dataframe.to_csv(RESULTS_DIR / "dataset_statistics.csv", index=False)
    issues_df.to_csv(RESULTS_DIR / "dataset_issues.csv", index=False)

    print_summary(dataframe, issues_df, mask_values)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
