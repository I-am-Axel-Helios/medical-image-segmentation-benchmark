from functools import partial
from typing import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import argparse

from src.models.baseline import predict_all_background, predict_all_foreground, predict_otsu, predict_kmeans
from src.evaluation.evaluator import load_image_and_mask, evaluate_prediction, aggregate_segmentation_metrics
from src.utils.image_processing import resize_image_and_mask


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

EXPECTED_SPLIT_SIZES = {
    "train": 700,
    "val": 150,
    "test": 150
}

REQUIRED_SPLIT_COLUMNS = {
    "image_id",
    "image_filename",
    "mask_filename",
    "image_path",
    "mask_path",
    "group_id",
    "group_size",
    "is_singleton",
    "positive_ratio",
    "stratum",
    "split"
}

def build_baseline_registry(seed: int = 42) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Build the registry of baseline segmentation configurations.

    Args:
        seed: Random seed used by K-means clustering.

    Returns:
        Dictionary mapping configuration names to prediction functions.
    """
    return {
        "all_background": predict_all_background,
        "all_foreground": predict_all_foreground,
        "otsu_binary": partial(predict_otsu, inverse=False),
        "otsu_inverse": partial(predict_otsu, inverse=True),
        "kmeans_brighter": partial(predict_kmeans, strategy="brighter", seed=seed),
        "kmeans_darker": partial(predict_kmeans, strategy="darker", seed=seed),
        "kmeans_smaller": partial(predict_kmeans, strategy="smaller", seed=seed),
        "kmeans_larger": partial(predict_kmeans, strategy="larger", seed=seed)
    }

def load_split_dataframe(split: str, splits_dir: Path = SPLITS_DIR) -> pd.DataFrame:
    """Load and validate a Kvasir-SEG dataset split.

    Args:
        split: Dataset split name (train, val or test).
        splits_dir: Directory containing the dataset split CSV files.

    Returns:
        Validated DataFrame containing the split metadata.

    Raises:
        ValueError: If the split name or CSV content is invalid.
        FileNotFoundError: If the requested CSV file does not exist.
    """
    if split not in EXPECTED_SPLIT_SIZES:
        raise ValueError(f"Invalid split: {split}. Expected one of {list(EXPECTED_SPLIT_SIZES)}.")

    split_path = splits_dir / f"{split}.csv"

    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    dataframe = pd.read_csv(split_path)

    missing_columns = REQUIRED_SPLIT_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if dataframe[list(REQUIRED_SPLIT_COLUMNS)].isna().any().any():
        raise ValueError(f"Missing values detected in split: {split}")

    if dataframe["image_id"].duplicated().any():
        raise ValueError(f"Duplicate image IDs detected in split: {split}")

    if dataframe["image_path"].duplicated().any():
        raise ValueError(f"Duplicate image paths detected in split: {split}")

    if not dataframe["split"].eq(split).all():
        raise ValueError(f"Inconsistent split labels in: {split_path}")

    expected_size = EXPECTED_SPLIT_SIZES[split]

    if len(dataframe) != expected_size:
        raise ValueError(f"Invalid split size for {split}: expected {expected_size}, got {len(dataframe)}.")

    return dataframe

def evaluate_baseline_configuration(configuration: str, predictor: Callable[[np.ndarray], np.ndarray], dataframe: pd.DataFrame, project_root: Path = PROJECT_ROOT, image_size: tuple[int, int] | None = None) -> pd.DataFrame:
    """Evaluate a baseline configuration on a dataset split.

    Args:
        configuration: Name of the baseline configuration.
        predictor: Callable returning a binary segmentation mask.
        dataframe: Validated DataFrame containing dataset metadata.
        project_root: Root directory used to resolve dataset paths.
        image_size: Optional target image size (height, width). None preserves the original resolution.

    Returns:
        DataFrame containing per-image metadata, segmentation metrics
        and inference times.

    Raises:
        ValueError: If the input DataFrame is empty.
    """
    if dataframe.empty:
        raise ValueError("Cannot evaluate an empty dataset split.")

    results = []

    for row in dataframe.itertuples(index=False):
        image_path = project_root / row.image_path
        mask_path = project_root / row.mask_path

        image, target = load_image_and_mask(image_path, mask_path)

        if image_size is not None:
            image, target = resize_image_and_mask(image, target, image_size)

        evaluation = evaluate_prediction(image, target, predictor)

        metadata = {
            "configuration": configuration,
            "image_id": row.image_id,
            "group_id": row.group_id,
            "split": row.split,
            "stratum": row.stratum,
            "positive_ratio": row.positive_ratio,
            "image_pixels": target.size
        }

        results.append({**metadata, **evaluation})

    return pd.DataFrame(results)

def evaluate_baseline_configurations(registry: dict[str, Callable[[np.ndarray], np.ndarray]], split_dataframe: pd.DataFrame, image_size: tuple[int, int] | None = None) -> pd.DataFrame:
    """Evaluate multiple baseline configurations on the same dataset split.

    Args:
        registry: Mapping between configuration names and prediction functions.
        split_dataframe: DataFrame containing the images and masks to evaluate.
        image_size: Optional target image size (height, width). None preserves the original resolution.

    Returns:
        Concatenated per-image results for all baseline configurations.
    """
    if not registry:
        raise ValueError("The baseline registry cannot be empty.")

    if split_dataframe.empty:
        raise ValueError("The split Dataframe cannot be empty.")

    configuration_results = []

    for configuration_name, predictor in registry.items():
        results = evaluate_baseline_configuration(configuration_name, predictor, split_dataframe, image_size=image_size)
        configuration_results.append(results)

    return pd.concat(configuration_results, ignore_index=True)

def summarize_baseline_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-image evaluation results for each baseline configuration.

    Args:
        results: DataFrame containing per-image segmentation results.

    Returns:
        DataFrame containing aggregated metrics for each configuration.
    """
    if results.empty:
        raise ValueError("Cannot summarize empty baseline results.")

    if "configuration" not in results.columns:
        raise ValueError("Missing configuration column in baseline results.")

    summaries = []

    for configuration_name, configuration_results in results.groupby("configuration", sort=False):
        summary = aggregate_segmentation_metrics(configuration_results)
        summaries.append({"configuration": configuration_name, **summary})

    return pd.DataFrame(summaries)

def save_baseline_results(results: pd.DataFrame, summary: pd.DataFrame, output_directory: str | Path, split: str) -> tuple[Path, Path]:
    """Save per-image and aggregated baseline results as CSV files.

    Args:
        results: DataFrame containing per-image evaluation results.
        summary: DataFrame containing aggregated configuration metrics.
        output_directory: Directory where the CSV files will be saved.
        split: Dataset split used for evaluation.

    Returns:
        Paths to the per-image and summary CSV files.
    """
    if results.empty:
        raise ValueError("Cannot save empty baseline results.")

    if summary.empty:
        raise ValueError("Cannot save an empty baseline summary.")

    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid dataset split: {split}")

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    results_path = output_directory / f"{split}_per_image.csv"
    summary_path = output_directory / f"{split}_summary.csv"

    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)

    return results_path, summary_path

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the baseline segmentation benchmark."""
    parser = argparse.ArgumentParser(description="Evaluate classical segmentation baselines on the Kvasir-SEG dataset.")

    parser.add_argument("--split", type=str, choices=["train", "val", "test"], default="val", help="Dataset split to evaluate.")
    parser.add_argument("--configurations", type=str, nargs="+", default=None, help="Baseline configurations to evaluate. Defaults to all configurations.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/baselines"), help="Directory where evaluation results will be saved.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of images to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used by stochastic baseline configurations.")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=None, help="Target image size (height width). Defaults to the original resolution.")
    arguments = parser.parse_args()

    if arguments.limit is not None and arguments.limit <= 0:
        parser.error("--limit must be a strictly positive integer.")

    if arguments.image_size is not None:
        if any(dimension <= 0 for dimension in arguments.image_size):
            parser.error("--image-size dimensions must be strictly positive integers.")

        arguments.image_size = tuple(arguments.image_size)
    return arguments

def select_baseline_configurations(registry: dict[str, Callable[[np.ndarray], np.ndarray]], configuration_names: list[str] | None = None) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Select and validate baseline configurations from the available registry.

    Args:
        registry: Dictionary mapping configuration names to prediction functions.
        configuration_names: Names of configurations to select. None selects all.

    Returns:
        Dictionary containing the selected baseline configurations.
    """
    if not registry:
        raise ValueError("The baseline registry is empty.")

    if configuration_names is None:
        return registry.copy()

    if not configuration_names:
        raise ValueError("No baseline configurations were selected.")

    if len(configuration_names) != len(set(configuration_names)):
        raise ValueError("Duplicate configurations are not allowed.")

    unknown_configurations = set(configuration_names) - set(registry)

    if unknown_configurations:
        raise ValueError(f"Unknown baseline configurations: {sorted(unknown_configurations)}")

    return {name: registry[name] for name in configuration_names}

def main() -> None:
    """Run the baseline segmentation benchmark from command-line arguments."""
    arguments = parse_arguments()

    if arguments.split == "test" and arguments.configurations is None:
        raise ValueError("Test evaluation requires explicitly selected baseline configurations.")

    registry = build_baseline_registry(seed=arguments.seed)
    selected_registry = select_baseline_configurations(registry, arguments.configurations)

    split_dataframe = load_split_dataframe(arguments.split)
    output_directory = arguments.output_dir

    if arguments.image_size is not None:
        height, width = arguments.image_size
        output_directory = output_directory / f"resized_{height}x{width}"

    if arguments.limit is not None:
        split_dataframe = split_dataframe.head(arguments.limit).copy()
        output_directory = output_directory / "smoke_tests"
    elif arguments.configurations is not None and arguments.split != "test":
        output_directory = output_directory / "selected_configurations"

    print("\nBaseline segmentation benchmark")
    print("-" * 50)
    print(f"Split: {arguments.split}")
    print(f"Number of images: {len(split_dataframe)}")
    print(f"Number of configurations: {len(selected_registry)}")
    print(f"Total predictions: {len(split_dataframe) * len(selected_registry)}")
    print(f"Random seed: {arguments.seed}")

    resolution = "original" if arguments.image_size is None else f"{arguments.image_size[0]}x{arguments.image_size[1]}"
    print(f"Image resolution: {resolution}")

    print(f"Output directory: {output_directory}")
    print(f"Configurations: {', '.join(selected_registry)}")
    print("-" * 50)

    results = evaluate_baseline_configurations(selected_registry, split_dataframe, image_size=arguments.image_size)
    summary = summarize_baseline_results(results)

    results_path, summary_path = save_baseline_results(results=results, summary=summary, output_directory=output_directory, split=arguments.split)

    display_columns = [
        "configuration",
        "num_images",
        "macro_accuracy",
        "macro_dice",
        "std_dice",
        "micro_dice",
        "macro_iou",
        "micro_iou",
        "mean_inference_time_ms",
    ]

    print("\nBenchmark summary:")
    print(summary[display_columns].to_string(index=False))

    print("\nResults successfully saved:")
    print(f"Per-image results: {results_path}")
    print(f"Summary results: {summary_path}")


if __name__ == "__main__":
    main()