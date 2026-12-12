from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.evaluate_baselines import PROJECT_ROOT, build_baseline_registry, load_split_dataframe
from src.evaluation.evaluator import load_image_and_mask
from src.utils.visualization import create_comparison_figure, save_figure


SELECTION_PATH = PROJECT_ROOT / "results/baselines/val_qualitative_selection.csv"
OUTPUT_DIRECTORY = PROJECT_ROOT / "figures/baselines/val"

OTSU_CONFIGURATION = "otsu_binary"
KMEANS_CONFIGURATION = "kmeans_brighter"

RANDOM_SEED = 42
FIGURE_DPI = 150


def generate_comparison_figures(selection: pd.DataFrame, split_dataframe: pd.DataFrame, output_directory: Path) -> list[Path]:
    """Generate and save qualitative comparison figures for selected images.

    Args:
        selection: DataFrame containing selected image identifiers and scores.
        split_dataframe: DataFrame containing validation image and mask paths.
        output_directory: Directory where comparison figures will be saved.

    Returns:
        Paths to the generated comparison figures.
    """
    if selection.empty:
        raise ValueError("The qualitative selection cannot be empty.")

    if selection["image_id"].duplicated().any():
        raise ValueError("Duplicate images in qualitative selection.")

    indexed_split = split_dataframe.set_index("image_id")

    if not indexed_split.index.is_unique:
        raise ValueError("Duplicate image identifiers in split dataframe.")

    missing_ids = set(selection["image_id"]) - set(indexed_split.index)

    if missing_ids:
        raise ValueError(f"Unknown image identifiers: {sorted(missing_ids)}")

    registry = build_baseline_registry(seed=RANDOM_SEED)

    otsu_predictor = registry[OTSU_CONFIGURATION]
    kmeans_predictor = registry[KMEANS_CONFIGURATION]

    saved_paths = []

    for index, row in enumerate(selection.itertuples(index=False), start=1):
        sample = indexed_split.loc[row.image_id]

        image_path = PROJECT_ROOT / sample["image_path"]
        mask_path = PROJECT_ROOT / sample["mask_path"]

        image, target = load_image_and_mask(image_path, mask_path)

        prediction_otsu = otsu_predictor(image)
        prediction_kmeans = kmeans_predictor(image)

        dice_scores = []

        for prediction in (prediction_otsu, prediction_kmeans):
            intersection = np.count_nonzero((prediction == 1) & (target == 1))
            denominator = np.count_nonzero(prediction) + np.count_nonzero(target)
            dice_scores.append(2 * intersection / denominator if denominator else 1.0)

        if not np.allclose(dice_scores, [row.dice_otsu, row.dice_kmeans], atol=1e-8, rtol=0):
            raise ValueError(f"Dice score mismatch for image {row.image_id}.")

        title = (
            f"{row.image_id} | {row.selection} | Stratum {row.stratum}\n"
            f"Positive ratio: {row.positive_ratio:.2%} | "
            f"Otsu Dice: {row.dice_otsu:.2%} | "
            f"K-means Dice: {row.dice_kmeans:.2%}"
        )

        figure = create_comparison_figure(
            image=image,
            target=target,
            prediction_a=prediction_otsu,
            prediction_b=prediction_kmeans,
            name_a="Otsu",
            name_b="K-means",
            title=title,
        )

        filename = f"{index:02d}_{row.selection}_{row.image_id}.png"
        output_path = output_directory / filename

        try:
            saved_path = save_figure(figure, output_path, dpi=FIGURE_DPI)
        finally:
            plt.close(figure)

        saved_paths.append(saved_path)

        print(f"[{index:02d}/{len(selection):02d}] Saved: {filename}")

    return saved_paths


def main() -> None:
    """Generate qualitative comparison figures for the validation split."""
    selection = pd.read_csv(SELECTION_PATH)
    split_dataframe = load_split_dataframe("val")

    print("\nBaseline qualitative comparison")
    print("-" * 50)
    print(f"Number of selected images: {len(selection)}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Figure resolution: {FIGURE_DPI} DPI")
    print(f"Output directory: {OUTPUT_DIRECTORY}")
    print("-" * 50)

    saved_paths = generate_comparison_figures(selection, split_dataframe, OUTPUT_DIRECTORY)

    print("\nGeneration completed successfully.")
    print(f"Number of generated figures: {len(saved_paths)}")
    print(f"Number of open figures: {len(plt.get_fignums())}")


if __name__ == "__main__":
    main()