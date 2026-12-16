"""Common evaluation engine for segmentation robustness experiments."""

from collections.abc import Callable, Iterable
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation.corruptions import CORRUPTION_LEVELS, apply_corruption
from src.evaluation.metrics import compute_confusion_counts, compute_metrics_from_counts


def get_corruption_conditions() -> list[tuple[str, str, float]]:
    """Return all predefined corruption conditions."""
    return [
        (corruption, severity, parameter)
        for corruption, levels in CORRUPTION_LEVELS.items()
        for severity, parameter in levels.items()
    ]



def compute_binary_counts(prediction: np.ndarray,target: np.ndarray) -> dict[str, int]:
    """Compute pixel-level confusion counts for binary masks."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)

    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes must match.")

    if prediction.ndim != 2 or prediction.size == 0:
        raise ValueError("Masks must be non-empty two-dimensional arrays.")

    if not np.isin(prediction, [0, 1]).all():
        raise ValueError("Prediction must be binary.")

    if not np.isin(target, [0, 1]).all():
        raise ValueError("Target must be binary.")

    return compute_confusion_counts(prediction, target)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide two values while handling a zero denominator."""
    return float(numerator / denominator) if denominator else default


def compute_binary_metrics(counts: dict[str, int]) -> dict[str, float]:
    """Compute segmentation metrics from confusion counts."""
    return compute_metrics_from_counts(**counts)


def evaluate_corrupted_sample(
    image: np.ndarray, target: np.ndarray,
    image_id: str, model_name: str,
    predictor: Callable[[np.ndarray], np.ndarray],
    corruption: str, severity: str,
    seed: int = 42
) -> dict:
    """Evaluate one segmentation method on one corrupted image.

    Args:
        image: Resized RGB uint8 image.
        target: Binary reference mask with values zero and one.
        image_id: Unique dataset image identifier.
        model_name: Name of the segmentation method.
        predictor: Callable returning a two-dimensional binary mask.
        corruption: Corruption family.
        severity: Corruption severity.
        seed: Global corruption seed.

    Returns:
        Per-image metadata, confusion counts and segmentation metrics.
    """
    corrupted_image = apply_corruption(
        image=image,
        corruption=corruption,
        severity=severity,
        image_id=image_id,
        seed=seed
    )

    if corrupted_image.shape != image.shape or corrupted_image.dtype != np.uint8:
        raise ValueError("Corruption must preserve image shape and dtype.")

    start = perf_counter()
    prediction = predictor(corrupted_image)
    inference_time_ms = (perf_counter() - start) * 1000.0

    counts = compute_binary_counts(prediction, target)
    metrics = compute_binary_metrics(counts)

    image_mae = np.abs(
        corrupted_image.astype(np.float32) - image.astype(np.float32)
    ).mean()

    return {
        "model": model_name,
        "image_id": image_id,
        "corruption": corruption,
        "severity": severity,
        "corruption_parameter": CORRUPTION_LEVELS[corruption][severity],
        "seed": seed,
        "image_height": image.shape[0],
        "image_width": image.shape[1],
        "image_pixels": target.size,
        "positive_pixels": counts["tp"] + counts["fn"],
        "negative_pixels": counts["tn"] + counts["fp"],
        "image_mae": float(image_mae),
        "inference_time_ms": inference_time_ms,
        **counts,
        **metrics,
    }


def evaluate_robustness(
    samples: Iterable[dict],
    model_name: str,
    predictor: Callable[[np.ndarray], np.ndarray],
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate a segmentation method across all corruption conditions."""
    records = []
    conditions = get_corruption_conditions()

    for sample in samples:
        for corruption, severity, _ in conditions:
            record = evaluate_corrupted_sample(
                image=sample["image"],
                target=sample["mask"],
                image_id=sample["image_id"],
                model_name=model_name,
                predictor=predictor,
                corruption=corruption,
                severity=severity,
                seed=seed,
            )

            records.append(record)

    if not records:
        raise ValueError("No robustness predictions were generated.")

    return pd.DataFrame(records)


def validate_robustness_results(
    dataframe: pd.DataFrame,
    expected_images: int,
) -> None:
    """Validate coverage and pixel-level consistency of robustness results."""
    if dataframe.empty:
        raise ValueError("Robustness results must not be empty.")

    key_columns = ["model", "image_id", "corruption", "severity"]

    if dataframe.duplicated(key_columns).any():
        raise ValueError("Duplicate robustness predictions detected.")

    count_columns = ["tp", "tn", "fp", "fn"]

    if (dataframe[count_columns] < 0).any().any():
        raise ValueError("Negative confusion counts detected.")

    total_pixels = dataframe[count_columns].sum(axis=1)

    if not total_pixels.eq(dataframe["image_pixels"]).all():
        raise ValueError("Inconsistent total pixel counts.")

    positive_pixels = dataframe["tp"] + dataframe["fn"]
    negative_pixels = dataframe["tn"] + dataframe["fp"]

    if not positive_pixels.eq(dataframe["positive_pixels"]).all():
        raise ValueError("Inconsistent positive pixel counts.")

    if not negative_pixels.eq(dataframe["negative_pixels"]).all():
        raise ValueError("Inconsistent negative pixel counts.")

    expected_conditions = {
        (corruption, severity)
        for corruption, severity, _ in get_corruption_conditions()
    }

    reference_ids = None

    for model_name, model_results in dataframe.groupby("model"):
        observed_conditions = set(
            zip(model_results["corruption"], model_results["severity"])
        )

        if observed_conditions != expected_conditions:
            raise ValueError(f"{model_name}: incomplete corruption conditions.")

        for _, group in model_results.groupby(["corruption", "severity"]):
            image_ids = set(group["image_id"])

            if len(group) != expected_images or len(image_ids) != expected_images:
                raise ValueError(f"{model_name}: incorrect image coverage.")

            if reference_ids is None:
                reference_ids = image_ids

            if image_ids != reference_ids:
                raise ValueError("Image IDs differ across experimental conditions.")

    reference_counts = dataframe.groupby("image_id")[
        ["image_pixels", "positive_pixels", "negative_pixels"]
    ].nunique()

    if (reference_counts != 1).any().any():
        raise ValueError("Reference pixel counts differ across conditions.")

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

    metrics = dataframe[metric_columns].to_numpy(dtype=float)

    if not np.isfinite(metrics).all():
        raise ValueError("Non-finite segmentation metrics detected.")

    if not ((metrics >= 0.0) & (metrics <= 1.0)).all():
        raise ValueError("Segmentation metrics must be between zero and one.")


def summarize_robustness_results(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate robustness metrics by model and corruption condition."""
    records = []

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

    group_columns = ["model", "corruption", "severity"]

    for keys, group in dataframe.groupby(group_columns, sort=False):
        model_name, corruption, severity = keys

        counts = {
            name: int(group[name].sum())
            for name in ["tp", "tn", "fp", "fn"]
        }

        micro_metrics = compute_binary_metrics(counts)

        record = {
            "model": model_name,
            "corruption": corruption,
            "severity": severity,
            "corruption_parameter": group["corruption_parameter"].iloc[0],
            "num_images": len(group),
            "mean_image_mae": group["image_mae"].mean(),
            "mean_inference_time_ms": group["inference_time_ms"].mean(),
            **counts,
        }

        for metric in metric_columns:
            record[f"macro_{metric}"] = group[metric].mean()
            record[f"std_{metric}"] = group[metric].std(ddof=0)
            record[f"micro_{metric}"] = micro_metrics[metric]

        records.append(record)

    return pd.DataFrame(records)


def add_clean_reference(
    summary: pd.DataFrame,
    clean_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Compare corrupted-image scores against clean-image scores."""
    reference = clean_summary[["model", "macro_dice", "macro_iou"]].copy()

    if reference["model"].duplicated().any():
        raise ValueError("Clean reference must contain one row per model.")

    reference = reference.rename(
        columns={
            "macro_dice": "clean_macro_dice",
            "macro_iou": "clean_macro_iou",
        }
    )

    result = summary.merge(
        reference,
        on="model",
        how="left",
        validate="many_to_one",
    )

    if result[["clean_macro_dice", "clean_macro_iou"]].isna().any().any():
        raise ValueError("Missing clean reference scores.")

    result["dice_drop_pp"] = (
        result["clean_macro_dice"] - result["macro_dice"]
    ) * 100.0

    result["iou_drop_pp"] = (
        result["clean_macro_iou"] - result["macro_iou"]
    ) * 100.0

    result["dice_retention_pct"] = (
        result["macro_dice"]
        / result["clean_macro_dice"].replace(0.0, np.nan)
    ) * 100.0

    result["iou_retention_pct"] = (
        result["macro_iou"]
        / result["clean_macro_iou"].replace(0.0, np.nan)
    ) * 100.0

    return result