from pathlib import Path
from time import perf_counter
from collections.abc import Callable

import cv2
import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_confusion_counts, compute_metrics_from_counts

def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Read an image from a file, including paths containing Unicode characters.

    Args:
        path: Path to the image file.
        flags: OpenCV image decoding flags.

    Returns:
        Decoded image as a NumPy array.

    Raises:
        ValueError: If the file cannot be read or decoded.
    """
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        raise ValueError(f"Unable to load image: {path}") from error

    if buffer.size == 0:
        raise ValueError(f"Unable to decode empty image file: {path}")

    try:
        image = cv2.imdecode(buffer, flags)
    except cv2.error as error:
        raise ValueError(f"Unable to decode empty image file: {path}")

    if image is None:
        raise ValueError(f"Unable to decode image: {path}")

    return image
    

def load_image_and_mask(image_path: str | Path, mask_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an RGB image and its corresponding binary segmentation mask."""
    try:
        image = read_image(image_path, cv2.IMREAD_COLOR)
    except ValueError as error:
        raise ValueError(f"Unable to load image: {image_path}") from error

    try:
        mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
    except ValueError as error:
        raise ValueError(f"Unable to load mask: {mask_path}") from error

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = (mask > 127).astype(np.uint8)

    if image.shape[:2] != mask.shape:
        raise ValueError(f"Image and mask dimensions do not match: {image.shape[:2]} != {mask.shape}")

    return image, mask

def evaluate_prediction(image: np.ndarray, target: np.ndarray, predictor: Callable[[np.ndarray], np.ndarray]) -> dict[str, int | float]:
    """Evaluate a segmentation predictor on a single image and measure its inference time."""
    start_time = perf_counter()
    prediction = predictor(image)
    inference_time_ms = (perf_counter() - start_time) * 1000.0

    counts = compute_confusion_counts(prediction, target)
    metrics = compute_metrics_from_counts(**counts)

    return {**counts, **metrics, "inference_time_ms": inference_time_ms}

def aggregate_segmentation_metrics(results: pd.DataFrame) -> dict[str, int | float]:
    """Aggregate per-image segmentation results into macro, micro and timing statistics."""
    count_names = ["tp", "tn", "fp", "fn"]
    metric_names = ["accuracy", "precision", "recall", "specificity", "balanced_accuracy", "dice", "iou", "f1_score"]
    required_columns = count_names + metric_names + ["inference_time_ms"]

    if results.empty:
        raise ValueError("Cannot aggregate empty evaluation results.")

    missing_columns = set(required_columns) - set(results.columns)

    if missing_columns:
        raise ValueError(f"Missing evaluation columns: {sorted(missing_columns)}")

    summary = {"num_images": len(results)}
    total_counts = {name: int(results[name].sum()) for name in count_names}

    summary.update(total_counts)

    for name in metric_names:
        summary[f"macro_{name}"] = float(results[name].mean())
        summary[f"std_{name}"] = float(results[name].std(ddof=0))

    micro_metrics = compute_metrics_from_counts(**total_counts)

    for name, value in micro_metrics.items():
        summary[f"micro_{name}"] = float(value)

    inference_times = results["inference_time_ms"]

    summary["mean_inference_time_ms"] = float(inference_times.mean())
    summary["std_inference_time_ms"] = float(inference_times.std(ddof=0))
    summary["median_inference_time_ms"] = float(inference_times.median())
    summary["min_inference_time_ms"] = float(inference_times.min())
    summary["max_inference_time_ms"] = float(inference_times.max())

    return summary