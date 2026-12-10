import numpy as np

def compute_confusion_counts(prediction: np.ndarray, target: np.ndarray) -> dict[str, int]:
    """Comoute oixel-level confusion counts for binary segmentation masks."""

    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have the same shape.")

    if prediction.size == 0:
        raise ValueError("Segmentation masks must not be empty arrays.")

    if not np.isin(prediction, [0, 1]).all():
        raise ValueError("Prediction must be a binary mask containingg only 0 and 1.")

    if not np.isin(target, [0, 1]).all():
        raise ValueError("Target must be a binary mask containing 0 and 1.")

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = int(np.count_nonzero(prediction & target))
    tn = int(np.count_nonzero(~prediction & ~target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def safe_divide(numerator: float, denominator: float, zero_division: float = 0.0) -> float:
    """Perform division with an explicit convention for zero denominators."""

    if denominator == 0:
        return float(zero_division)

    return float(numerator / denominator)


def compute_metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict[str, float]:
    """Compute binary segmentation metrics from pixel-level confusion counts."""

    if min(tp, tn, fp, fn) < 0:
        raise ValueError("Confusion counts must be non-negative.")

    total = tp + tn + fp + fn
    if total == 0:
        raise ValueError("Confusion countss must represent at least one pixel.")

    accuracy = safe_divide(tp+tn, total)
    precision = safe_divide(tp, tp+fp)
    recall = safe_divide(tp, tp+fn)
    specificity = safe_divide(tn, tn+fp)
    balanced_accuracy = (recall + specificity) / 2
    dice = safe_divide(2*tp, 2*tp+fp+fn, zero_division=1.0)
    iou = safe_divide(tp, tp+fp+fn, zero_division=1.0)
    f1_score = dice

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "dice": dice,
        "iou": iou,
        "f1_score": f1_score,
    }


def compute_segmentation_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Compute binary segmentation metrics directly from prediction and target masks."""

    counts = compute_confusion_counts(prediction, target)
    return compute_metrics_from_counts(**counts)