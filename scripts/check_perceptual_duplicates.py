import argparse
from itertools import combinations
from pathlib import Path

import cv2 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "dataset" / "perceptual_duplicates"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
HASH_IMAGE_SIZE = 32
HASH_SIZE = 8
DEFAULT_THRESHOLD = 8
PAIRS_PER_FIGURE = 5


def find_images():
    image_directories = sorted(path for path in DATA_DIR.rglob("images") if path.is_dir())

    if len(image_directories) != 1:
        raise RuntimeError(f"Excepted one image directory, found {len(image_directories)}: {image_directories}")

    image_paths = sorted(path for path in image_directories[0].iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)

    if not image_paths:
        raise RuntimeError("No images found.")

    return image_paths


def read_image(image_path, flags=cv2.IMREAD_COLOR):
    image_buffer = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_buffer, flags)

    if image is None:
        raise ValueError(f"Unable to decode image: {image_path}")

    return image


def compute_phash(image_path):
    image = read_image(image_path, cv2.IMREAD_GRAYSCALE)
    resized_image = cv2.resize(image, (HASH_IMAGE_SIZE, HASH_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    dct_coefficients = cv2.dct(resized_image.astype(np.float32))
    low_frequencies = dct_coefficients[:HASH_SIZE, :HASH_SIZE]
    median_value = np.median(low_frequencies)
    binary_hash = (low_frequencies > median_value).flatten()
    integer_hash = int.from_bytes(np.packbits(binary_hash).tobytes(), byteorder="big")

    return integer_hash


def hamming_distance(hash_a, hash_b):
    return (hash_a ^ hash_b).bit_count()


def compute_hashes(image_paths):
    hashes = {}

    for image_path in tqdm(image_paths, desc="Computing perceptual hashes"):
        hashes[image_path] = compute_phash(image_path)

    return hashes


def find_candidates_pairs(hashes, threshold):
    candidates = []
    total_comparisons = len(hashes) * (len(hashes) - 1) // 2

    pairs = combinations(hashes.items(), 2)

    for (path_a, hash_a), (path_b, hash_b) in tqdm(pairs, total=total_comparisons, desc="Comparing perceptual hashes"):
        distance = hamming_distance(hash_a, hash_b)

        if distance <= threshold:
            similarity = 100 * (1 - distance / (HASH_SIZE ** 2))

            candidates.append({
                "image_a": path_a.relative_to(PROJECT_ROOT).as_posix(),
                "image_b": path_b.relative_to(PROJECT_ROOT).as_posix(),
                "hamming_distance": distance,
                "hash_similarity": similarity,
                "review_status": "pending"
            })

    candidates.sort(key=lambda pair: (pair["hamming_distance"], pair["image_a"], pair["image_b"]))

    return candidates


def save_report(candidates):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    columns = ["image_a", "image_b", "hamming_distance", "hash_similarity", "review_status"]

    dataframe = pd.DataFrame(candidates, columns=columns)
    output_path = RESULTS_DIR / "perceptual_duplicates.csv"
    
    dataframe.to_csv(output_path, index=False)

    print(f"Report saved: {output_path}")

    return dataframe


def visualize_candidate_pairs(candidates):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for old_figure in FIGURES_DIR.glob("candidate_pairs_*.png"):
        old_figure.unlink()

    if not candidates:
        print("No candidate pairs to visualize.")
        return

    for start in range(0, len(candidates), PAIRS_PER_FIGURE):
        batch = candidates[start:start + PAIRS_PER_FIGURE]

        figure, axes = plt.subplots(len(batch), 2, figsize=(12, 4 * len(batch)), squeeze=False)

        for row, candidate in enumerate(batch):
            for column, key in enumerate(("image_a", "image_b")):
                image_path = PROJECT_ROOT / candidate[key]
                image = read_image(image_path, cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                axes[row, column].imshow(image)
                axes[row, column].set_title(f"Pair {start + row + 1} - Image {'A' if column == 0 else 'B'}\n{image_path.stem}", fontsize=9)
                axes[row, column].axis("off")

            axes[row, 1].set_xlabel(f"Hamming distance: {candidate['hamming_distance']} / 64")
            axes[row, 1].set_title(f"Pair {start + row + 1} - Image B\nDistance: {candidate['hamming_distance']} / 64\n{Path(candidate['image_b']).stem}", fontsize=9)

        figure.suptitle("Kvasir-SEG - Perceptual duplicate candidates", fontsize=15)
        figure.tight_layout(rect=(0, 0, 1, 0.97))

        figure_number = start // PAIRS_PER_FIGURE + 1

        output_path = FIGURES_DIR / f"candidate_pairs_{figure_number:03d}.png"

        figure.savefig(output_path, dpi=150, bbox_inches="tight")

        plt.close(figure)

        print(f"Saved: {output_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Detect potential perceptual duplicates in Kvasir-SEG.")
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD, help="Maximum Hamming distance.")

    args = parser.parse_args()

    if not 0 <= args.threshold <= HASH_SIZE ** 2:
        parser.error("THreshold must be between 0 and 64.")

    image_paths = find_images()

    print(f"Number of images: {len(image_paths)}")
    print(f"Hash size: {HASH_SIZE ** 2} bits")
    print(f"Hamming threshold: {args.threshold}")

    hashes = compute_hashes(image_paths)
    candidates = find_candidates_pairs(hashes, args.threshold)
    dataframe = save_report(candidates)

    print("\n" + "=" * 60)
    print("PERCEPTUAL DUPLICATE DETECTION SUMMARY")
    print("=" * 60)

    print(f"Images analyzed: {len(image_paths)}")
    print(f"Total comparisons: {len(image_paths) * (len(image_paths) - 1) // 2}")
    print(f"Candidate pairs: {len(candidates)}")

    if not dataframe.empty:
        unique_images = set(dataframe["image_a"]) | set(dataframe["image_b"])

        print(f"Unique images involved: {len(unique_images)}")
        print("\nHamming distance distribution:")
        print(dataframe["hamming_distance"].value_counts().sort_index().to_string())

    visualize_candidate_pairs(candidates)

    print("\nPerceptual duplicate detection completed successfully.")


if __name__ == "__main__":
    main()