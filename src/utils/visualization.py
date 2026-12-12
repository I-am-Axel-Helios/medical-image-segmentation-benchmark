import numpy as np

TRUE_NEGATIVE_COLOR = (0, 0, 0)             # Noir
TRUE_POSITIVE_COLOR = (34, 197, 94)         # Vert
FALSE_POSITIVE_COLOR = (59, 130, 246)       # Bleu
FALSE_NEGATIVE_COLOR = (239, 68, 68)        # Rouge

def create_error_map(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Create an RGB error map from two binary segmentation masks.

    Args:
        prediction: Predicted binary mask of shape (H, W).
        target: Ground truth binary mask of shape (H, W).

    Returns:
        RGB error map of shape (H, W, 3) and dtype uint8.

    Raises:
        ValueError: If the masks are empty, non-binary, non-2D
            or have different shapes.
    """
    if prediction.ndim != 2 or target.ndim != 2:
        raise ValueError("Prediction and target must be two-dimensional masks.")

    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must jave the same shape.")

    if prediction.size == 0:
        raise ValueError("Prediction and target must not be empty.")

    if not np.isin(prediction, [0, 1]).all():
        raise ValueError("Prediction must contain only binary values.")

    if not np.isin(target, [0, 1]).all():
        raise ValueError("Target must contain only binary values.")

    true_negatives = (prediction == 0) & (target == 0)
    true_positives = (prediction == 1) & (target == 1)
    false_positives = (prediction == 1) & (target == 0)
    false_negatives = (prediction == 0) & (target == 1)

    error_map = np.zeros((*target.shape, 3), dtype=np.uint8)

    error_map[true_negatives] = TRUE_NEGATIVE_COLOR
    error_map[true_positives] = TRUE_POSITIVE_COLOR
    error_map[false_positives] = FALSE_POSITIVE_COLOR
    error_map[false_negatives] = FALSE_NEGATIVE_COLOR
    
    return error_map