from pathlib import Path
import argparse

import pandas as pd
import numpy as np

from src.evaluation.metrics import compute_metrics_from_counts
from src.evaluation.evaluator import aggregate_segmentation_metrics
from src.utils.benchmark_visualization import generate_benchmark_figures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

EXPECTED_NUM_IMAGES = 150
EXPECTED_IMAGE_SIZE = (256, 256)
EXPECTED_IMAGE_PIXELS = EXPECTED_IMAGE_SIZE[0] * EXPECTED_IMAGE_SIZE[1]

SUPPORTED_SPLITS = ("val", "test")

MODEL_ORDER = (
    "Otsu",
    "K-means",
    "U-Net",
    "DeepLabV3+",
    "SegFormer",
)

BASELINE_CONFIGURATIONS = {
    "Otsu": "otsu_binary",
    "K-means": "kmeans_brighter",
}

NEURAL_EXPERIMENTS = {
    "U-Net": "unet_bce_dice",
    "DeepLabV3+": "deeplabv3plus_bce_dice",
    "SegFormer": "segformer_bce_dice",
}

MODEL_FAMILIES = {
    "Otsu": "classical",
    "K-means": "classical",
    "U-Net": "cnn",
    "DeepLabV3+": "cnn",
    "SegFormer": "transformer",
}

MODEL_DEVICES = {
    "Otsu": "cpu",
    "K-means": "cpu",
    "U-Net": "cuda",
    "DeepLabV3+": "cuda",
    "SegFormer": "cuda",
}

METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "balanced_accuracy",
    "dice",
    "iou",
    "f1_score",
)

BENCHMARK_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "balanced_accuracy",
    "dice",
    "iou",
    "f1_score",
)

BENCHMARK_TIMING_COLUMNS = (
    "mean_inference_time_ms",
    "std_inference_time_ms",
    "median_inference_time_ms",
    "min_inference_time_ms",
    "max_inference_time_ms",
)

MODEL_DEVICES = {
    "Otsu": "cpu",
    "K-means": "cpu",
    "U-Net": "cuda",
    "DeepLabV3+": "cuda",
    "SegFormer": "cuda",
}

MODEL_FAMILIES = {
    "Otsu": "Classical",
    "K-means": "Classical",
    "U-Net": "CNN",
    "DeepLabV3+": "CNN",
    "SegFormer": "Transformer",
}

BENCHMARK_OUTPUT_DIR = Path("results/benchmark")

BENCHMARK_FIGURES_DIR = Path("figures/benchmark")

def resolve_result_paths(model_name: str, split: str = "test", results_dir: str | Path = RESULTS_DIR) -> tuple[Path, Path]:
    """Resolve the per-image and summary result paths for a benchmark model.

    Args:
        model_name: Display name of the benchmark model.
        split: Dataset split to compare.
        results_dir: Root directory containing experiment results.

    Returns:
        Paths to the per-image and summary CSV files.

    Raises:
        ValueError: If the model name or dataset split is unsupported.
    """
    if model_name not in MODEL_ORDER:
        raise ValueError(f"Unknown benchmark model: {model_name}")

    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported benchmark split: {split}")

    results_dir = Path(results_dir)

    if model_name in BASELINE_CONFIGURATIONS:
        evaluation_dir = results_dir / "baselines" / "resized_256x256"

        if split == "val":
            evaluation_dir = evaluation_dir / "selected_configurations"
    else:
        experiment_name = NEURAL_EXPERIMENTS[model_name]
        evaluation_dir = results_dir / experiment_name / "evaluation"

    per_image_path = evaluation_dir / f"{split}_per_image.csv"
    summary_path = evaluation_dir / f"{split}_summary.csv"

    return per_image_path, summary_path

def normalize_per_image_results(per_image: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Normalize per-image result schemas across benchmark models.

    Args:
        per_image: DataFrame containing individual evaluation results.
        model_name: Display name of the benchmark model.

    Returns:
        DataFrame with a standardized per-image result schema.

    Raises:
        ValueError: If the required confusion counts are missing or invalid.
    """
    normalized = per_image.copy()

    if model_name in NEURAL_EXPERIMENTS and "image_pixels" not in normalized.columns:
        count_columns = ["tp", "tn", "fp", "fn"]

        missing_columns = sorted(set(count_columns) - set(normalized.columns))

        if missing_columns:
            raise ValueError(f"{model_name}: missing confusion count columns: {missing_columns}.")

        for column in count_columns:
            if not pd.api.types.is_numeric_dtype(normalized[column]):
                raise ValueError(f"{model_name}: non-numeric confusion counts in {column}.")

        counts = normalized[count_columns].to_numpy(dtype=np.float64)

        if not np.isfinite(counts).all():
            raise ValueError(f"{model_name}: non-finite confusion counts.")

        if (counts < 0).any():
            raise ValueError(f"{model_name}: negative confusion counts.")

        if not np.equal(counts, np.floor(counts)).all():
            raise ValueError(f"{model_name}: non-integer confusion counts.")

        normalized["image_pixels"] = normalized[count_columns].sum(axis=1)

    return normalized

def load_model_results(model_name: str, split: str = "test", results_dir: str | Path = RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load individual and aggregated results for a benchmark model.

    Args:
        model_name: Display name of the benchmark model.
        split: Dataset split to compare.
        results_dir: Root directory containing experiment results.

    Returns:
        Per-image and summary DataFrames for the selected model.

    Raises:
        FileNotFoundError: If a required result file does not exist.
        ValueError: If the result files contain invalid or missing data.
    """
    per_image_path, summary_path = resolve_result_paths(model_name, split, results_dir)

    for path in (per_image_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"Benchmark result file not found: {path}")

    per_image = pd.read_csv(per_image_path)
    summary = pd.read_csv(summary_path)

    if model_name in BASELINE_CONFIGURATIONS:
        configuration = BASELINE_CONFIGURATIONS[model_name]

        for dataframe in (per_image, summary):
            if "configuration" not in dataframe.columns:
                raise ValueError(f"Missing configuration column for {model_name}.")

        per_image = per_image.loc[per_image["configuration"] == configuration].copy()
        summary = summary.loc[summary["configuration"] == configuration].copy()

    if per_image.empty:
        raise ValueError(f"No per-image results found for {model_name} on {split}.")

    if summary.empty:
        raise ValueError(f"No summary results found for {model_name} on {split}.")

    if len(per_image) != EXPECTED_NUM_IMAGES:
        raise ValueError(f"Invalid number of images for {model_name}: expected {EXPECTED_NUM_IMAGES}, got {len(per_image)}.")

    if len(summary) != 1:
        raise ValueError(f"Expected one summary row for {model_name}, got {len(summary)}.")

    per_image = normalize_per_image_results(per_image, model_name)

    per_image.insert(0, "model_name", model_name)
    summary.insert(0, "model_name", model_name)

    per_image = per_image.reset_index(drop=True)
    summary = summary.reset_index(drop=True)

    return per_image, summary

def validate_per_image_results(per_image: pd.DataFrame, model_name: str) -> None:
    """Validate the integrity of individual segmentation results.

    Args:
        per_image: DataFrame containing per-image evaluation results.
        model_name: Display name of the benchmark model.

    Raises:
        ValueError: If the results violate benchmark integrity requirements.
    """
    count_columns = ["tp", "tn", "fp", "fn"]

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "balanced_accuracy",
        "dice",
        "iou",
        "f1_score",
    ]

    required_columns = [
        "model_name",
        "image_id",
        "image_pixels",
        "inference_time_ms",
        *count_columns,
        *metric_columns,
    ]

    missing_columns = sorted(set(required_columns) - set(per_image.columns))

    if missing_columns:
        raise ValueError(f"{model_name}: missing per-image columns: {missing_columns}.")

    if len(per_image) != EXPECTED_NUM_IMAGES:
        raise ValueError(f"{model_name}: invalid number of per-image results.")

    if not per_image["model_name"].eq(model_name).all():
        raise ValueError(f"{model_name}: inconsistent model identifiers.")

    image_ids = per_image["image_id"]

    if image_ids.isna().any() or image_ids.astype(str).str.strip().eq("").any():
        raise ValueError(f"{model_name}: missing or empty image identifiers.")

    if not image_ids.is_unique:
        raise ValueError(f"{model_name}: duplicate image identifiers.")

    numeric_columns = [
        "image_pixels",
        "inference_time_ms",
        *count_columns,
        *metric_columns,
    ]

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(per_image[column]):
            raise ValueError(f"{model_name}: non-numeric values in {column}.")

        if not np.isfinite(per_image[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{model_name}: non-finite values in {column}.")

    counts = per_image[count_columns].to_numpy(dtype=np.float64)

    if (counts < 0).any():
        raise ValueError(f"{model_name}: negative confusion counts.")

    if not np.equal(counts, np.floor(counts)).all():
        raise ValueError(f"{model_name}: non-integer confusion counts.")

    if not per_image["image_pixels"].eq(EXPECTED_IMAGE_PIXELS).all():
        raise ValueError(f"{model_name}: invalid image pixel counts.")

    confusion_totals = per_image[count_columns].sum(axis=1)

    if not confusion_totals.eq(per_image["image_pixels"]).all():
        raise ValueError(f"{model_name}: inconsistent confusion count totals.")

    metrics = per_image[metric_columns].to_numpy(dtype=np.float64)

    if ((metrics < 0) | (metrics > 1)).any():
        raise ValueError(f"{model_name}: metrics outside the [0, 1] interval.")

    if per_image["inference_time_ms"].lt(0).any():
        raise ValueError(f"{model_name}: negative inference times.")

def validate_summary_results(per_image: pd.DataFrame, summary: pd.DataFrame, model_name: str) -> None:
    """Validate aggregated benchmark results against individual predictions.

    Args:
        per_image: Validated per-image evaluation results.
        summary: DataFrame containing aggregated evaluation results.
        model_name: Display name of the benchmark model.

    Raises:
        ValueError: If individual or aggregated metrics are inconsistent.
    """
    if len(summary) != 1:
        raise ValueError(f"{model_name}: expected exactly one summary row.")

    if "model_name" not in summary.columns:
        raise ValueError(f"{model_name}: missing model_name in summary.")

    if not summary["model_name"].eq(model_name).all():
        raise ValueError(f"{model_name}: inconsistent summary model identifier.")

    for row in per_image.itertuples(index=False):
        expected_metrics = compute_metrics_from_counts(tp=int(row.tp), tn=int(row.tn), fp=int(row.fp), fn=int(row.fn))

        for metric in METRIC_NAMES:
            actual_value = getattr(row, metric)
            expected_value = expected_metrics[metric]

            if not np.isclose(actual_value, expected_value, rtol=1e-8, atol=1e-10):
                raise ValueError(f"{model_name}: inconsistent {metric} for image {row.image_id}: expected {expected_value}, got {actual_value}.")

    expected_summary = aggregate_segmentation_metrics(per_image)

    missing_columns = sorted(set(expected_summary) - set(summary.columns))

    if missing_columns:
        raise ValueError(f"{model_name}: missing summary columns: {missing_columns}.")

    summary_row = summary.iloc[0]

    exact_columns = {"num_images", "tp", "tn", "fp", "fn"}

    for column, expected_value in expected_summary.items():
        actual_value = summary_row[column]

        if not pd.api.types.is_numeric_dtype(summary[column]):
            raise ValueError(f"{model_name}: non-numeric summary value in {column}.")

        if not np.isfinite(actual_value):
            raise ValueError(f"{model_name}: non-finite summary value in {column}.")

        if column in exact_columns:
            if actual_value != expected_value:
                raise ValueError(f"{model_name}: inconsistent {column}: expected {expected_value}, got {actual_value}.")
        elif not np.isclose(actual_value, expected_value, rtol=1e-8, atol=1e-10):
            raise ValueError(f"{model_name}: inconsistent {column}: expected {expected_value}, got {actual_value}.")

def extract_reference_statistics(per_image: pd.DataFrame) -> pd.DataFrame:
    """Extract ground-truth pixel statistics indexed by image identifier."""
    reference = per_image[["image_id", "image_pixels"]].copy()

    reference["positive_pixels"] = per_image["tp"] + per_image["fn"]
    reference["negative_pixels"] = per_image["tn"] + per_image["fp"]

    return reference.set_index("image_id").sort_index()

def validate_cross_model_consistency(model_results: dict[str, pd.DataFrame], split: str) -> None:
    """Validate ground-truth consistency across all benchmark methods.

    Args:
        model_results: Validated per-image results indexed by model name.
        split: Dataset split being evaluated.

    Raises:
        ValueError: If models use inconsistent evaluation references.
    """
    expected_models = set(MODEL_ORDER)
    actual_models = set(model_results)

    missing_models = sorted(expected_models - actual_models)
    unexpected_models = sorted(actual_models - expected_models)

    if missing_models or unexpected_models:
        raise ValueError(f"{split}: inconsistent benchmark methods. Missing: {missing_models}. Unexpected: {unexpected_models}.")

    reference_model = MODEL_ORDER[0]
    reference = extract_reference_statistics(model_results[reference_model])

    for model_name in MODEL_ORDER:
        current = extract_reference_statistics(model_results[model_name])

        missing_ids = reference.index.difference(current.index)
        unexpected_ids = current.index.difference(reference.index)

        if len(missing_ids) > 0 or len(unexpected_ids) > 0:
            raise ValueError(f"{split}/{model_name}: inconsistent image IDs relative to {reference_model}. Missing: {missing_ids.tolist()}. Unexpected: {unexpected_ids.tolist()}.")

        for column in reference.columns:
            mismatches = current[column].ne(reference[column])

            if mismatches.any():
                mismatched_ids = current.index[mismatches].tolist()

                raise ValueError(f"{split}/{model_name}: inconsistent {column} relative to {reference_model} for images {mismatched_ids}.")

def build_benchmark_record(model_name: str, split: str, summary: pd.DataFrame) -> dict:
    """Build a standardized benchmark record from validated summary results.

    Args:
        model_name: Benchmark method name.
        split: Dataset split.
        summary: Validated single-row summary DataFrame.

    Returns:
        Dictionary containing model metadata and evaluation metrics.
    """
    if model_name not in MODEL_ORDER:
        raise ValueError(f"Unknown benchmark method: {model_name}.")

    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split: {split}.")

    if len(summary) != 1:
        raise ValueError(f"{model_name}: expected exactly one summary row.")

    row = summary.iloc[0]

    record = {
        "model": model_name,
        "family": MODEL_FAMILIES[model_name],
        "split": split,
        "device": MODEL_DEVICES[model_name],
        "image_height": 256,
        "image_width": 256,
        "num_images": int(row["num_images"]),
    }

    for column in ("tp", "tn", "fp", "fn"):
        record[column] = int(row[column])

    for metric in BENCHMARK_METRICS:
        for aggregation in ("macro", "micro", "std"):
            column = f"{aggregation}_{metric}"
            record[column] = float(row[column])

    for column in BENCHMARK_TIMING_COLUMNS:
        record[column] = float(row[column])

    return record

def collect_benchmark_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, validate and consolidate all benchmark results.

    Returns:
        Tuple containing consolidated summary results and per-image results.
    """
    summary_records = []
    per_image_records = []

    for split in SUPPORTED_SPLITS:
        model_results = {}

        for model_name in MODEL_ORDER:
            per_image, summary = load_model_results(model_name, split)

            validate_per_image_results(per_image, model_name)
            validate_summary_results(per_image, summary, model_name)

            model_results[model_name] = per_image

            summary_record = build_benchmark_record(model_name, split, summary)
            summary_records.append(summary_record)

            individual_results = per_image.copy()

            individual_results["model"] = model_name
            individual_results["family"] = MODEL_FAMILIES[model_name]
            individual_results["device"] = MODEL_DEVICES[model_name]
            individual_results["split"] = split

            per_image_records.append(individual_results)

        validate_cross_model_consistency(model_results, split)

    benchmark_summary = pd.DataFrame(summary_records)
    benchmark_per_image = pd.concat(per_image_records, ignore_index=True)

    return benchmark_summary, benchmark_per_image

def build_model_rankings(benchmark_summary: pd.DataFrame) -> pd.DataFrame:
    """Rank benchmark methods independently for each dataset split."""
    rankings = benchmark_summary.copy()

    ranking_metrics = {
        "macro_dice": False,
        "micro_dice": False,
        "macro_iou": False,
        "macro_precision": False,
        "macro_recall": False,
        "macro_specificity": False,
        "macro_balanced_accuracy": False,
        "std_dice": True,
    }

    for metric, ascending in ranking_metrics.items():
        rankings[f"rank_{metric}"] = rankings.groupby("split")[metric].rank(method="min", ascending=ascending).astype(int)

    rankings["rank_inference_time"] = rankings.groupby(["split", "device"])["mean_inference_time_ms"].rank(method="min", ascending=True).astype(int)

    rankings = rankings.sort_values(["split", "rank_macro_dice", "model"])

    return rankings.reset_index(drop=True)

def build_generalization_comparison(benchmark_summary: pd.DataFrame) -> pd.DataFrame:
    """Compare validation and test segmentation performance for each method."""
    comparison_metrics = (
        "macro_dice",
        "micro_dice",
        "macro_iou",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "macro_balanced_accuracy",
        "std_dice",
    )

    records = []

    for model_name in MODEL_ORDER:
        model_results = benchmark_summary[benchmark_summary["model"].eq(model_name)]

        validation = model_results[model_results["split"].eq("val")]
        test = model_results[model_results["split"].eq("test")]

        if len(validation) != 1 or len(test) != 1:
            raise ValueError(f"{model_name}: expected one validation and one test result.")

        validation = validation.iloc[0]
        test = test.iloc[0]

        record = {
            "model": model_name,
            "family": MODEL_FAMILIES[model_name],
        }

        for metric in comparison_metrics:
            validation_value = float(validation[metric])
            test_value = float(test[metric])

            record[f"val_{metric}"] = validation_value
            record[f"test_{metric}"] = test_value
            record[f"delta_{metric}"] = test_value - validation_value
            record[f"delta_{metric}_pp"] = 100 * (test_value - validation_value)

        records.append(record)

    return pd.DataFrame(records)

def attach_stratum_metadata(per_image: pd.DataFrame, root_dir: str | Path = ".") -> pd.DataFrame:
    """Attach canonical lesion-size metadata from the dataset split files.

    Args:
        per_image: Consolidated per-image benchmark results.
        root_dir: Project root directory.

    Returns:
        Per-image results enriched with canonical stratum metadata.
    """
    root_dir = Path(root_dir)

    metadata_frames = []

    for split in SUPPORTED_SPLITS:
        split_path = root_dir / "data" / "splits" / f"{split}.csv"

        if not split_path.is_file():
            raise FileNotFoundError(f"Split file not found: {split_path}.")

        metadata = pd.read_csv(split_path)

        required_columns = {"image_id", "split", "stratum", "positive_ratio"}

        missing_columns = required_columns - set(metadata.columns)

        if missing_columns:
            raise ValueError(f"{split}: missing metadata columns: {sorted(missing_columns)}.")

        metadata = metadata[["image_id", "split", "stratum", "positive_ratio"]].copy()

        if metadata["image_id"].duplicated().any():
            raise ValueError(f"{split}: duplicate image IDs in split metadata.")

        if not metadata["split"].eq(split).all():
            raise ValueError(f"{split}: inconsistent split metadata.")

        if metadata.isna().any().any():
            raise ValueError(f"{split}: missing values in split metadata.")

        metadata_frames.append(metadata)

    metadata = pd.concat(metadata_frames, ignore_index=True)

    if not metadata["stratum"].isin([0, 1, 2, 3]).all():
        raise ValueError("Invalid lesion-size stratum detected.")

    if not metadata["positive_ratio"].between(0, 1).all():
        raise ValueError("Invalid positive pixel ratio detected.")

    results = per_image.drop(columns=["stratum", "positive_ratio"], errors="ignore")

    results = results.merge(metadata, on=["image_id", "split"], how="left", validate="many_to_one")

    if results[["stratum", "positive_ratio"]].isna().any().any():
        raise ValueError("Missing canonical metadata after merging benchmark results.")

    if len(results) != len(per_image):
        raise ValueError("Unexpected row count after metadata enrichment.")

    results["stratum"] = results["stratum"].astype(int)

    return results

def build_stratum_comparison(per_image: pd.DataFrame) -> pd.DataFrame:
    """Aggregate segmentation performance by model, split and lesion-size stratum."""
    required_columns = {
        "model", "split", "stratum", "image_id",
        "positive_ratio", "image_pixels",
        "tp", "tn", "fp", "fn",
        "dice", "iou", "precision", "recall", "specificity",
        "balanced_accuracy", "inference_time_ms",
    }

    missing_columns = required_columns - set(per_image.columns)

    if missing_columns:
        raise ValueError(f"Missing stratum comparison columns: {sorted(missing_columns)}.")

    records = []

    grouped = per_image.groupby(["split", "model", "stratum"], sort=False)

    for (split, model_name, stratum), group in grouped:
        tp = int(group["tp"].sum())
        tn = int(group["tn"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())

        target_pixels = tp + fn
        predicted_pixels = tp + fp

        dice_denominator = 2 * tp + fp + fn
        iou_denominator = tp + fp + fn

        micro_dice = 2 * tp / dice_denominator if dice_denominator else 1.0
        micro_iou = tp / iou_denominator if iou_denominator else 1.0

        relative_area_error = (predicted_pixels - target_pixels) / target_pixels if target_pixels else np.nan

        record = {
            "split": split,
            "model": model_name,
            "stratum": int(stratum),
            "num_images": len(group),
            "mean_original_positive_ratio": float(group["positive_ratio"].mean()),
            "target_pixels": target_pixels,
            "predicted_pixels": predicted_pixels,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "macro_dice": float(group["dice"].mean()),
            "std_dice": float(group["dice"].std(ddof=0)),
            "median_dice": float(group["dice"].median()),
            "macro_iou": float(group["iou"].mean()),
            "micro_dice": micro_dice,
            "micro_iou": micro_iou,
            "macro_precision": float(group["precision"].mean()),
            "macro_recall": float(group["recall"].mean()),
            "macro_specificity": float(group["specificity"].mean()),
            "macro_balanced_accuracy": float(group["balanced_accuracy"].mean()),
            "zero_dice_images": int(group["dice"].eq(0).sum()),
            "dice_below_0_5": int(group["dice"].lt(0.5).sum()),
            "dice_at_least_0_9": int(group["dice"].ge(0.9).sum()),
            "undersegmented_images": int((group["tp"] + group["fp"]).lt(group["tp"] + group["fn"]).sum()),
            "oversegmented_images": int((group["tp"] + group["fp"]).gt(group["tp"] + group["fn"]).sum()),
            "global_relative_area_error": relative_area_error,
            "mean_inference_time_ms": float(group["inference_time_ms"].mean()),
        }

        records.append(record)

    comparison = pd.DataFrame(records)

    return comparison.sort_values(["split", "stratum", "model"]).reset_index(drop=True)

def build_efficiency_comparison(benchmark_summary: pd.DataFrame) -> pd.DataFrame:
    """Build an inference efficiency comparison with device-aware rankings."""
    columns = [
        "model",
        "family",
        "split",
        "device",
        "image_height",
        "image_width",
        "num_images",
        "macro_dice",
        "mean_inference_time_ms",
        "std_inference_time_ms",
        "median_inference_time_ms",
        "min_inference_time_ms",
        "max_inference_time_ms",
    ]

    efficiency = benchmark_summary[columns].copy()

    if not np.isfinite(efficiency["mean_inference_time_ms"]).all():
        raise ValueError("Non-finite inference time detected.")

    if not efficiency["mean_inference_time_ms"].gt(0).all():
        raise ValueError("Mean inference times must be strictly positive.")

    efficiency["estimated_images_per_second"] = 1000 / efficiency["mean_inference_time_ms"]

    efficiency["latency_cv"] = efficiency["std_inference_time_ms"] / efficiency["mean_inference_time_ms"]

    efficiency["device_latency_rank"] = efficiency.groupby(["split", "device"])["mean_inference_time_ms"].rank(method="min", ascending=True).astype(int)

    efficiency = efficiency.sort_values(["split", "device", "device_latency_rank"])

    return efficiency.reset_index(drop=True)

def save_benchmark_tables(tables: dict[str, pd.DataFrame], output_dir: str | Path = BENCHMARK_OUTPUT_DIR) -> dict[str, Path]:
    """Save consolidated benchmark tables as CSV files.

    Args:
        tables: Mapping between table names and DataFrames.
        output_dir: Destination directory.

    Returns:
        Dictionary containing the generated CSV file paths.
    """
    if not tables:
        raise ValueError("No benchmark tables were provided.")

    for name, dataframe in tables.items():
        if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid benchmark table name: {name}.")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"{name}: expected a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError(f"Cannot save empty benchmark table: {name}.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = {}

    for name, dataframe in tables.items():
        output_path = output_dir / f"{name}.csv"

        dataframe.to_csv(output_path, index=False)

        saved_paths[name] = output_path

    return saved_paths

def build_benchmark_tables(root_dir: str | Path = ".") -> dict[str, pd.DataFrame]:
    """Build all validated comparative benchmark tables."""
    benchmark_summary, benchmark_per_image = collect_benchmark_results()

    benchmark_per_image = attach_stratum_metadata(benchmark_per_image, root_dir=root_dir)

    rankings = build_model_rankings(benchmark_summary)
    generalization = build_generalization_comparison(benchmark_summary)
    stratum_comparison = build_stratum_comparison(benchmark_per_image)
    efficiency = build_efficiency_comparison(benchmark_summary)

    return {
        "benchmark_summary": benchmark_summary,
        "benchmark_per_image": benchmark_per_image,
        "model_rankings": rankings,
        "generalization_comparison": generalization,
        "stratum_comparison": stratum_comparison,
        "efficiency_comparison": efficiency,
    }

def parse_args() -> argparse.Namespace:
    """Parse comparative benchmark command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Consolidate, validate and visualize segmentation benchmark results."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCHMARK_OUTPUT_DIR,
        help="Directory used to save consolidated benchmark tables.",
    )

    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=BENCHMARK_FIGURES_DIR,
        help="Directory used to save benchmark figures.",
    )

    parser.add_argument(
        "--plot-split",
        choices=SUPPORTED_SPLITS,
        default="test",
        help="Dataset split used for split-specific figures.",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output figure resolution.",
    )

    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Generate benchmark tables without figures.",
    )

    return parser.parse_args()

def print_benchmark_report(tables: dict[str, pd.DataFrame]) -> None:
    """Print the main comparative benchmark findings."""
    rankings = tables["model_rankings"]
    generalization = tables["generalization_comparison"]
    strata = tables["stratum_comparison"]
    efficiency = tables["efficiency_comparison"]

    print("\nFinal test benchmark")
    print("-" * 100)

    ranking_columns = [
        "rank_macro_dice",
        "model",
        "macro_dice",
        "micro_dice",
        "macro_iou",
        "macro_precision",
        "macro_recall",
        "std_dice",
    ]

    test_rankings = rankings.loc[rankings["split"].eq("test")]

    print(test_rankings[ranking_columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    print("\nValidation-to-test comparison")
    print("-" * 100)

    generalization_columns = [
        "model",
        "val_macro_dice",
        "test_macro_dice",
        "delta_macro_dice_pp",
    ]

    print(generalization[generalization_columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    print("\nTest Macro Dice by lesion-size stratum")
    print("-" * 100)

    test_strata = strata.loc[strata["split"].eq("test")]

    pivot = test_strata.pivot(
        index="model",
        columns="stratum",
        values="macro_dice",
    ).reindex(MODEL_ORDER)

    print(pivot.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nInference efficiency")
    print("-" * 100)

    efficiency_columns = [
        "model",
        "device",
        "mean_inference_time_ms",
        "estimated_images_per_second",
        "device_latency_rank",
    ]

    test_efficiency = efficiency.loc[efficiency["split"].eq("test")]

    print(test_efficiency[efficiency_columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))

def main() -> None:
    """Run the complete comparative benchmark pipeline."""
    args = parse_args()

    if args.dpi <= 0:
        raise ValueError("DPI must be strictly positive.")

    print("Medical image segmentation comparative benchmark")
    print("=" * 100)

    print(f"Number of methods: {len(MODEL_ORDER)}")
    print(f"Dataset splits: {', '.join(SUPPORTED_SPLITS)}")
    print(f"Output directory: {args.output_dir}")
    print(f"Figures directory: {args.figures_dir}")
    print(f"Plot split: {args.plot_split}")
    print(f"Generate figures: {not args.skip_figures}")

    tables = build_benchmark_tables()

    saved_tables = save_benchmark_tables(
        tables,
        output_dir=args.output_dir,
    )

    print_benchmark_report(tables)

    print("\nGenerated benchmark tables")
    print("-" * 100)

    for name, path in saved_tables.items():
        print(f"{name}: {path}")

    if not args.skip_figures:
        saved_figures = generate_benchmark_figures(
            tables,
            output_dir=args.figures_dir,
            split=args.plot_split,
            dpi=args.dpi,
        )

        print("\nGenerated benchmark figures")
        print("-" * 100)

        for name, path in saved_figures.items():
            print(f"{name}: {path}")

        print(f"\nTotal figures generated: {len(saved_figures)}")

    print(f"Total tables generated: {len(saved_tables)}")

    print("\nBenchmark comparison completed successfully.")


if __name__ == "__main__":
    main()