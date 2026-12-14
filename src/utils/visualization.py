import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch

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

def create_error_map_legend() -> list[Patch]:
    """Create legend handles for segmentation error map colors."""
    color_mapping = {
        "True negative (TN)": TRUE_NEGATIVE_COLOR,
        "True positive (TP)": TRUE_POSITIVE_COLOR,
        "False positive (FP)": FALSE_POSITIVE_COLOR,
        "False negative (FN)": FALSE_NEGATIVE_COLOR,
    }

    handles = []

    for label, color in color_mapping.items():
        normalized_color = tuple(channel / 255.0 for channel in color)
        handles.append(Patch(facecolor=normalized_color, edgecolor="gray", label=label))

    return handles

def create_comparison_figure(image: np.ndarray, target: np.ndarray, prediction_a: np.ndarray, prediction_b: np.ndarray, name_a: str, name_b: str, title: str = "") -> Figure:
    """Create a qualitative comparison figure for two segmentation models.

    Args:
        image: Original RGB image of shape (H, W, 3).
        target: Ground truth binary mask of shape (H, W).
        prediction_a: Binary mask predicted by the first model.
        prediction_b: Binary mask predicted by the second model.
        name_a: Name of the first segmentation model.
        name_b: Name of the second segmentation model.
        title: Optional overall figure title.

    Returns:
        Matplotlib figure containing six comparison panels.

    Raises:
        ValueError: If the image or segmentation masks are invalid.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (H, W, 3).")

    if image.shape[:2] != target.shape:
        raise ValueError("Image and target must have matching spatial dimensions.")

    error_map_a = create_error_map(prediction_a, target)
    error_map_b = create_error_map(prediction_b, target)

    figure, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original image")

    axes[1, 0].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("Ground truth")

    axes[0, 1].imshow(prediction_a, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title(f"{name_a} prediction")

    axes[0, 2].imshow(error_map_a)
    axes[0, 2].set_title(f"{name_a} error map")

    axes[1, 1].imshow(prediction_b, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title(f"{name_b} prediction")

    axes[1, 2].imshow(error_map_b)
    axes[1, 2].set_title(f"{name_b} error map")

    for axis in axes.flat:
        axis.axis("off")

    if title:
        figure.suptitle(title, fontsize=14)

    figure.legend(handles=create_error_map_legend(), loc="lower center", ncol=4)

    figure.subplots_adjust(left=0.03, right=0.97, bottom=0.10, top=0.90, wspace=0.08, hspace=0.25)

    return figure

def save_figure(figure: Figure, output_path: str | Path, dpi: int = 150) -> Path:
    """Save a Matplotlib figure to disk.

    Args:
        figure: Matplotlib figure to save.
        output_path: Destination file path.
        dpi: Output resolution in dots per inch.

    Returns:
        Path to the saved figure.

    Raises:
        ValueError: If the resolution is invalid or the file extension is missing.
    """
    if dpi <= 0:
        raise ValueError("Figure resolution must be strictly positive.")

    output_path = Path(output_path)

    if not output_path.suffix:
        raise ValueError("Output path must include a file extension.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")

    return output_path

def create_prediction_figure(
    image: np.ndarray, target: np.ndarray,
    probability: np.ndarray, prediction: np.ndarray,
    model_name: str = "U-Net", title: str = "") -> Figure:
    """Create a six-panel qualitative segmentation figure.

    Args:
        image: RGB image with shape (H, W, 3).
        target: Binary ground truth mask with shape (H, W).
        probability: Probability map with shape (H, W).
        prediction: Binary predicted mask with shape (H, W).
        model_name: Name of the evaluated model.
        title: Optional figure title.

    Returns:
        Matplotlib figure containing six visualization panels.

    Raises:
        ValueError: If input shapes or values are invalid.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (H, W, 3).")

    expected_shape = image.shape[:2]

    for name, array in [("target", target), ("probability", probability), ("prediction", prediction)]:
        if array.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}.")

        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains non-finite values.")

    if not np.isin(target, [0, 1]).all():
        raise ValueError("Target must be binary.")

    if not np.isin(prediction, [0, 1]).all():
        raise ValueError("Prediction must be binary.")

    if probability.min() < 0.0 or probability.max() > 1.0:
        raise ValueError("Probabilities must be between 0 and 1.")

    if image.dtype == np.uint8:
        display_image = image.astype(np.float32) / 255.0
    else:
        display_image = image.astype(np.float32)

    if display_image.min() < 0.0 or display_image.max() > 1.0:
        raise ValueError("Image values must be in [0, 1] or uint8.")

    overlay = display_image.copy()
    positive_pixels = prediction.astype(bool)
    overlay_color = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    overlay[positive_pixels] = 0.6 * overlay[positive_pixels] + 0.4 * overlay_color

    error_map = create_error_map(prediction, target)

    figure, axes = plt.subplots(2, 3, figsize=(14, 9))

    axes[0, 0].imshow(display_image)
    axes[0, 0].set_title("Original image")

    axes[0, 1].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Ground truth")

    probability_plot = axes[0, 2].imshow(probability, cmap="viridis", vmin=0, vmax=1)
    axes[0, 2].set_title("Probability map")

    figure.colorbar(probability_plot, ax=axes[0, 2], fraction=0.046, pad=0.04)

    axes[1, 0].imshow(prediction, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title(f"{model_name} prediction")

    axes[1, 1].imshow(overlay)
    axes[1, 1].set_title("Prediction overlay")

    axes[1, 2].imshow(error_map)
    axes[1, 2].set_title("Segmentation error map")

    for axis in axes.flat:
        axis.axis("off")

    figure.legend(
        handles=create_error_map_legend(),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02)
    )

    if title:
        figure.suptitle(title, fontsize=14, fontweight="bold")

    figure.subplots_adjust(
        left=0.03, right=0.97,
        top=0.91, bottom=0.10,
        wspace=0.15, hspace=0.18
    )

    return figure