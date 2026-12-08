from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "Kvasir-SEG"
STATISTICS_PATH = PROJECT_ROOT / "results" / "dataset_statistics.csv"
FIGURES_DIR = PROJECT_ROOT / "figures" / "dataset"

RANDOM_SEED = 42
MASK_THRESHOLD = 127
DPI = 150


def load_statistics():
    dataframe = pd.read_csv(STATISTICS_PATH)

    if dataframe.empty:
        raise ValueError("Dataset statistics are empty.")

    return dataframe


def save_figure(figure, filename):
    output_path = FIGURES_DIR / filename
    figure.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved: {output_path.name}")


def plot_image_dimensions(dataframe):
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].hist(dataframe["height"], bins=30, color="steelblue", edgecolor="black")
    axes[0].set_title("Image height distribution")
    axes[0].set_xlabel("Height (pixels)")
    axes[0].set_ylabel("Number of images")

    axes[1].hist(dataframe["width"], bins=30, color="darkorange", edgecolor="black")
    axes[1].set_title("Image width distribution")
    axes[1].set_xlabel("Width (pixels)")
    axes[1].set_ylabel("Number of images")

    axes[2].scatter(dataframe["width"], dataframe["height"], alpha=0.4, s=15)
    axes[2].set_title("Width versus height")
    axes[2].set_xlabel("Width (pixels)")
    axes[2].set_ylabel("Height (pixels)")

    for axis in axes:
        axis.grid(alpha=0.2)

    figure.suptitle("Kvasir-SEG — Image dimensions", fontsize=16)
    figure.tight_layout()

    save_figure(figure, "image_dimensions.png")


def plot_positive_ratio(dataframe):
    ratios = dataframe["positive_ratio"] * 100

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(ratios, bins=30, color="seagreen", edgecolor="black")
    axes[0].axvline(ratios.mean(), color="red", linestyle="--", label=f"Mean: {ratios.mean():.2f}%")
    axes[0].axvline(ratios.median(), color="orange", linestyle="--", label=f"Median: {ratios.median():.2f}%")
    axes[0].set_title("Positive pixel ratio distribution")
    axes[0].set_xlabel("Positive pixels (%)")
    axes[0].set_ylabel("Number of images")
    axes[0].legend()

    axes[1].boxplot(ratios, patch_artist=True, boxprops={"facecolor": "lightgreen"})
    axes[1].set_title("Positive pixel ratio boxplot")
    axes[1].set_ylabel("Positive pixels (%)")
    axes[1].set_xticks([])

    for axis in axes:
        axis.grid(alpha=0.2)

    figure.suptitle("Kvasir-SEG — Polyp area distribution", fontsize=16)
    figure.tight_layout()

    save_figure(figure, "positive_ratio_distribution.png")


def plot_connected_components(dataframe):
    counts = dataframe["connected_components"].value_counts().sort_index()

    figure, axis = plt.subplots(figsize=(10, 5))

    bars = axis.bar(counts.index, counts.values, color="mediumpurple", edgecolor="black")

    axis.bar_label(bars, padding=3)
    axis.set_title("Connected components per mask")
    axis.set_xlabel("Number of connected components")
    axis.set_ylabel("Number of masks")
    axis.set_xticks(counts.index)
    axis.set_ylim(0, counts.max() * 1.15)
    axis.grid(axis="y", alpha=0.2)

    figure.tight_layout()

    save_figure(figure, "connected_components_distribution.png")


def load_image_and_mask(record):
    image_path = DATASET_DIR / "images" / record["image_filename"]
    mask_path = DATASET_DIR / "masks" / record["mask_filename"]

    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        raise ValueError(f"Unable to read pair: {record['image_id']}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    binary_mask = (mask > MASK_THRESHOLD).astype(np.uint8)

    if image.shape[:2] != binary_mask.shape:
        raise ValueError(f"Dimension mismatch: {record['image_id']}")

    return image, binary_mask


def create_overlay(image, mask, alpha=0.4):
    overlay = image.copy()
    positive_pixels = mask == 1

    color = np.array([0, 255, 0], dtype=np.float32)

    overlay[positive_pixels] = ((1 - alpha) * image[positive_pixels] + alpha * color).astype(np.uint8)

    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    return overlay


def plot_samples(records, filename, title):
    figure, axes = plt.subplots(len(records), 3, figsize=(12, 3.5 * len(records)), squeeze=False)

    for index, (_, record) in enumerate(records.iterrows()):
        image, mask = load_image_and_mask(record)
        overlay = create_overlay(image, mask)

        ratio = record["positive_ratio"] * 100
        components = record["connected_components"]

        axes[index, 0].imshow(image)
        axes[index, 0].set_title(f"Original — {image.shape[1]} x {image.shape[0]}")

        axes[index, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[index, 1].set_title(f"Mask — {ratio:.2f}% positive")

        axes[index, 2].imshow(overlay)
        axes[index, 2].set_title(f"Overlay — {components} component(s)")

        for axis in axes[index]:
            axis.axis("off")

    figure.suptitle(title, fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.97))

    save_figure(figure, filename)


def plot_random_samples(dataframe):
    samples = dataframe.sample(n=min(5, len(dataframe)), random_state=RANDOM_SEED)
    plot_samples(samples, "random_samples.png", "Kvasir-SEG — Random samples")


def plot_polyp_size_examples(dataframe):
    ratios = dataframe["positive_ratio"]

    minimum_index = ratios.idxmin()
    median_index = (ratios - ratios.median()).abs().idxmin()
    maximum_index = ratios.idxmax()

    samples = dataframe.loc[[minimum_index, median_index, maximum_index]]

    plot_samples(samples, "polyp_size_examples.png", "Kvasir-SEG — Small, median and large polyps")


def plot_fragmented_masks(dataframe):
    samples = dataframe.sort_values("connected_components", ascending=False).head(5)
    plot_samples(samples, "fragmented_masks.png", "Kvasir-SEG — Most fragmented masks")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = load_statistics()

    print(f"Loaded statistics for {len(dataframe)} images.")

    plot_image_dimensions(dataframe)
    plot_positive_ratio(dataframe)
    plot_connected_components(dataframe)
    plot_random_samples(dataframe)
    plot_polyp_size_examples(dataframe)
    plot_fragmented_masks(dataframe)

    print("\nAll dataset visualizations generated successfully.")


if __name__ == "__main__":
    main()