import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "image_id",
    "height",
    "width",
    "target_positive_ratio",
    "prediction_positive_ratio",
    "tp",
    "tn",
    "fp",
    "fn",
    "dice",
    "iou",
    "precision",
    "recall",
]

COUNT_COLUMNS = ["tp", "tn", "fp", "fn"]

METRIC_COLUMNS = ["dice", "iou", "precision", "recall"]

RATIO_COLUMNS = ["target_positive_ratio", "prediction_positive_ratio"]

DICE_BINS = [0.0, 0.2, 0.5, 0.7, 0.8, 0.9, 1.0]

DICE_LABELS = [
    "[0.0, 0.2)",
    "[0.2, 0.5)",
    "[0.5, 0.7)",
    "[0.7, 0.8)",
    "[0.8, 0.9)",
    "[0.9, 1.0]",
]

def load_evaluation_results(results_path: str | Path, split_path: str | Path) -> pd.DataFrame:
    """Load and validate per-image evaluation results and dataset strata.

    Args:
        results_path: Path to the per-image evaluation CSV file.
        split_path: Path to the corresponding dataset split CSV file.

    Returns:
        A validated DataFrame containing evaluation results and strata.

    Raises:
        FileNotFoundError: If an input file does not exist.
        ValueError: If the input data is invalid or inconsistent.
    """
    results_path = Path(results_path)
    split_path = Path(split_path)

    if not results_path.is_file():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    results = pd.read_csv(results_path)
    split = pd.read_csv(split_path)

    if results.empty:
        raise ValueError("Evaluation results cannot be empty.")

    missing_columns = set(REQUIRED_COLUMNS) - set(results.columns)

    if missing_columns:
        raise ValueError(f"Missing evaluation columns: {sorted(missing_columns)}")

    missing_split_columns = {"image_id", "stratum"} - set(split.columns)

    if missing_split_columns:
        raise ValueError(f"Missing split columns: {sorted(missing_split_columns)}")

    if results[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Evaluation results contain missing values.")

    if split[["image_id", "stratum"]].isna().any().any():
        raise ValueError("Dataset split contains missing values.")

    if results["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in evaluation results.")

    if split["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in dataset split.")

    if set(results["image_id"]) != set(split["image_id"]):
        raise ValueError("Evaluation results and dataset split contain different image IDs.")

    numeric_columns = [column for column in REQUIRED_COLUMNS if column != "image_id"]

    for column in numeric_columns:
        results[column] = pd.to_numeric(results[column], errors="raise")

    if not np.isfinite(results[numeric_columns].to_numpy()).all():
        raise ValueError("Evaluation results contain non-finite values.")

    integer_columns = COUNT_COLUMNS + ["height", "width"]

    if (results[integer_columns] % 1 != 0).any().any():
        raise ValueError("Pixel counts and image dimensions must be integers.")

    if (results[COUNT_COLUMNS] < 0).any().any():
        raise ValueError("Confusion counts cannot be negative.")

    if (results[["height", "width"]] <= 0).any().any():
        raise ValueError("Image dimensions must be positive.")

    bounded_columns = METRIC_COLUMNS + RATIO_COLUMNS

    if ((results[bounded_columns] < 0) | (results[bounded_columns] > 1)).any().any():
        raise ValueError("Metrics and positive ratios must be between 0 and 1.")

    total_pixels = results[COUNT_COLUMNS].sum(axis=1)
    expected_pixels = results["height"] * results["width"]

    if not total_pixels.eq(expected_pixels).all():
        raise ValueError("Confusion counts do not match image dimensions.")

    if "stratum" in results.columns:
        results = results.drop(columns="stratum")

    results = results.merge(
        split[["image_id", "stratum"]],
        on="image_id",
        how="left",
        validate="one_to_one",
    )

    return results

def compute_dice_statistics(results: pd.DataFrame) -> dict[str, int | float]:
    """Compute descriptive statistics and failure rates for Dice scores."""
    dice = results["dice"]
    num_images = len(dice)

    return {
        "num_images": num_images,
        "mean_dice": float(dice.mean()),
        "std_dice": float(dice.std(ddof=0)),
        "min_dice": float(dice.min()),
        "max_dice": float(dice.max()),
        "q1_dice": float(dice.quantile(0.25)),
        "median_dice": float(dice.median()),
        "q3_dice": float(dice.quantile(0.75)),
        "iqr_dice": float(dice.quantile(0.75) - dice.quantile(0.25)),
        "num_zero_dice": int((dice == 0).sum()),
        "num_dice_below_020": int((dice < 0.2).sum()),
        "num_dice_below_050": int((dice < 0.5).sum()),
        "num_dice_at_least_070": int((dice >= 0.7).sum()),
        "num_dice_at_least_080": int((dice >= 0.8).sum()),
        "num_dice_at_least_090": int((dice >= 0.9).sum()),
        "zero_dice_rate": float((dice == 0).mean()),
        "dice_below_050_rate": float((dice < 0.5).mean()),
        "dice_at_least_090_rate": float((dice >= 0.9).mean()),
    }

def compute_dice_distribution(results: pd.DataFrame) -> pd.DataFrame:
    """Count images within predefined Dice score intervals."""
    dice = results["dice"]
    num_images = len(dice)
    records = []

    for index, label in enumerate(DICE_LABELS):
        lower = DICE_BINS[index]
        upper = DICE_BINS[index + 1]

        if index == len(DICE_LABELS) - 1:
            selected = (dice >= lower) & (dice <= upper)
        else:
            selected = (dice >= lower) & (dice < upper)

        count = int(selected.sum())

        records.append({
            "interval": label,
            "lower_bound": lower,
            "upper_bound": upper,
            "count": count,
            "proportion": count / num_images,
            "percentage": 100.0 * count / num_images,
        })

    return pd.DataFrame(records)

def compute_area_statistics(results: pd.DataFrame) -> dict[str, int | float]:
    """Analyze predicted foreground areas and relative area errors."""
    target_area = results["tp"] + results["fn"]
    prediction_area = results["tp"] + results["fp"]

    area_difference = prediction_area - target_area
    valid_targets = target_area > 0

    relative_area_error = area_difference[valid_targets] / target_area[valid_targets]

    total_target_area = int(target_area.sum())
    total_prediction_area = int(prediction_area.sum())

    global_relative_error = (total_prediction_area - total_target_area) / total_target_area if total_target_area > 0 else np.nan

    return {
        "num_images": len(results),
        "num_nonempty_targets": int(valid_targets.sum()),
        "num_empty_targets": int((target_area == 0).sum()),
        "num_empty_predictions": int((prediction_area == 0).sum()),
        "num_missed_foregrounds": int((valid_targets & (prediction_area == 0)).sum()),
        "num_undersegmented": int((area_difference < 0).sum()),
        "num_oversegmented": int((area_difference > 0).sum()),
        "num_equal_area": int((area_difference == 0).sum()),
        "undersegmentation_rate": float((area_difference < 0).mean()),
        "oversegmentation_rate": float((area_difference > 0).mean()),
        "mean_target_positive_ratio": float(results["target_positive_ratio"].mean()),
        "mean_prediction_positive_ratio": float(results["prediction_positive_ratio"].mean()),
        "total_target_area": total_target_area,
        "total_prediction_area": total_prediction_area,
        "mean_relative_area_error": float(relative_area_error.mean()),
        "median_relative_area_error": float(relative_area_error.median()),
        "std_relative_area_error": float(relative_area_error.std(ddof=0)),
        "mean_absolute_relative_area_error": float(relative_area_error.abs().mean()),
        "global_relative_area_error": float(global_relative_error),
    }

def compute_pixel_statistics(results: pd.DataFrame) -> dict[str, int | float]:
    """Aggregate pixel-level confusion counts and error proportions."""
    counts = {name: int(results[name].sum()) for name in COUNT_COLUMNS}

    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]

    total_pixels = tp + tn + fp + fn
    total_errors = fp + fn

    return {
        **counts,
        "total_pixels": total_pixels,
        "total_correct_pixels": tp + tn,
        "total_errors": total_errors,
        "pixel_error_rate": total_errors / total_pixels,
        "false_positive_share": fp / total_errors if total_errors > 0 else 0.0,
        "false_negative_share": fn / total_errors if total_errors > 0 else 0.0,
        "fn_fp_ratio": fn / fp if fp > 0 else (np.inf if fn > 0 else np.nan),
    }

def compute_stratum_statistics(results: pd.DataFrame) -> pd.DataFrame:
    """Compute segmentation performance and area statistics for each stratum."""
    records = []

    for stratum, group in results.groupby("stratum", sort=True):
        dice_statistics = compute_dice_statistics(group)
        area_statistics = compute_area_statistics(group)

        records.append({
            "stratum": int(stratum),
            "num_images": len(group),
            "mean_target_positive_ratio": float(group["target_positive_ratio"].mean()),
            "mean_prediction_positive_ratio": float(group["prediction_positive_ratio"].mean()),
            "macro_dice": dice_statistics["mean_dice"],
            "std_dice": dice_statistics["std_dice"],
            "median_dice": dice_statistics["median_dice"],
            "min_dice": dice_statistics["min_dice"],
            "max_dice": dice_statistics["max_dice"],
            "macro_iou": float(group["iou"].mean()),
            "macro_precision": float(group["precision"].mean()),
            "macro_recall": float(group["recall"].mean()),
            "num_zero_dice": dice_statistics["num_zero_dice"],
            "num_dice_below_050": dice_statistics["num_dice_below_050"],
            "num_dice_at_least_090": dice_statistics["num_dice_at_least_090"],
            "num_undersegmented": area_statistics["num_undersegmented"],
            "num_oversegmented": area_statistics["num_oversegmented"],
            "num_empty_predictions": area_statistics["num_empty_predictions"],
            "mean_relative_area_error": area_statistics["mean_relative_area_error"],
            "mean_absolute_relative_area_error": area_statistics["mean_absolute_relative_area_error"],
            "global_relative_area_error": area_statistics["global_relative_area_error"],
        })

    return pd.DataFrame(records)

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for segmentation error analysis."""
    parser = argparse.ArgumentParser(description="Analyze segmentation performance and prediction errors.")

    parser.add_argument("--results", type=Path, required=True, help="Path to the per-image evaluation CSV file.")
    parser.add_argument("--split", type=Path, required=True, help="Path to the dataset split CSV file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for generated analysis reports.")

    return parser.parse_args()


def save_analysis_reports(results: pd.DataFrame, output_dir: str | Path) -> dict[str, Path]:
    """Compute and save segmentation error analysis reports.

    Args:
        results: Validated per-image segmentation evaluation results.
        output_dir: Directory where analysis reports are saved.

    Returns:
        Mapping between report names and their output paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = {
        "dice_statistics": pd.DataFrame([compute_dice_statistics(results)]),
        "dice_distribution": compute_dice_distribution(results),
        "area_statistics": pd.DataFrame([compute_area_statistics(results)]),
        "pixel_statistics": pd.DataFrame([compute_pixel_statistics(results)]),
        "stratum_statistics": compute_stratum_statistics(results),
    }

    output_paths = {}

    for name, report in reports.items():
        output_path = output_dir / f"{name}.csv"
        report.to_csv(output_path, index=False)
        output_paths[name] = output_path

    return output_paths

def main() -> None:
    """Run the segmentation error analysis pipeline."""
    args = parse_args()

    print("--- ERROR ANALYSIS CONFIGURATION ---")
    print(f"Results: {args.results}")
    print(f"Split: {args.split}")
    print(f"Output directory: {args.output_dir}")

    results = load_evaluation_results(results_path=args.results, split_path=args.split)

    print("\n--- DATA SUMMARY ---")
    print(f"Number of images: {len(results)}")
    print(f"Unique image IDs: {results['image_id'].nunique()}")
    print(f"Macro Dice: {results['dice'].mean():.6f}")

    output_paths = save_analysis_reports(results, args.output_dir)

    print("\n--- GENERATED REPORTS ---")

    for name, path in output_paths.items():
        print(f"{name}: {path}")

    print("\n--- FINAL CHECK ---")
    print(f"Generated reports: {len(output_paths)}")
    print(f"All reports available: {all(path.is_file() for path in output_paths.values())}")
    print("Segmentation error analysis completed successfully.")


if __name__ == "__main__":
    main()