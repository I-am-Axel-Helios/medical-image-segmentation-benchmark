"""Prediction adapters for segmentation robustness experiments."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_baselines import build_baseline_registry
from src.evaluation.inference import (
    load_trained_model,
    predict_masks,
    predict_probabilities,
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

SUPPORTED_METHODS = (
    *BASELINE_CONFIGURATIONS,
    *NEURAL_EXPERIMENTS,
)


def validate_rgb_image(image: np.ndarray) -> None:
    """Validate an RGB uint8 input image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (H, W, 3).")

    if image.dtype != np.uint8:
        raise TypeError("Image must have dtype uint8.")

    if image.size == 0:
        raise ValueError("Image must not be empty.")


def create_baseline_predictor(
    model_name: str,
    seed: int = 42,
) -> Callable[[np.ndarray], np.ndarray]:
    """Create a predictor using an existing classical baseline."""
    if model_name not in BASELINE_CONFIGURATIONS:
        raise ValueError(f"Unsupported baseline: {model_name}")

    registry = build_baseline_registry(seed=seed)
    configuration = BASELINE_CONFIGURATIONS[model_name]
    baseline = registry[configuration]

    def predictor(image: np.ndarray) -> np.ndarray:
        """Generate a binary mask using the selected baseline."""
        validate_rgb_image(image)

        prediction = np.asarray(baseline(image))

        if prediction.shape != image.shape[:2]:
            raise ValueError("Baseline prediction shape is invalid.")

        if not np.isin(prediction, [0, 1]).all():
            raise ValueError("Baseline prediction must be binary.")

        return prediction.astype(np.uint8)

    return predictor


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert an RGB uint8 image into a normalized BCHW tensor."""
    validate_rgb_image(image)

    normalized = image.astype(np.float32) / 255.0
    channels_first = np.ascontiguousarray(normalized.transpose(2, 0, 1))

    return torch.from_numpy(channels_first).unsqueeze(0)


def create_neural_predictor(
    model_name: str,
    checkpoint_root: str | Path,
    device: str | torch.device = "cpu",
    threshold: float = 0.5,
    image_size: tuple[int, int] = (256, 256),
) -> Callable[[np.ndarray], np.ndarray]:
    """Restore a trained model and expose a NumPy prediction interface.

    Args:
        model_name: Supported neural segmentation model.
        checkpoint_root: Directory containing experiment checkpoints.
        device: CPU or CUDA inference device.
        threshold: Binary segmentation probability threshold.
        image_size: Expected input spatial dimensions.

    Returns:
        Callable accepting RGB images and returning binary masks.
    """
    if model_name not in NEURAL_EXPERIMENTS:
        raise ValueError(f"Unsupported neural model: {model_name}")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between zero and one.")

    device = torch.device(device)
    experiment = NEURAL_EXPERIMENTS[model_name]
    checkpoint_path = Path(checkpoint_root) / experiment / "best.pt"

    model, config = load_trained_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    configured_size = tuple(config["data"]["image_size"])

    if configured_size != tuple(image_size):
        raise ValueError("Checkpoint image size differs from benchmark size.")

    model.eval()

    @torch.inference_mode()
    def predictor(image: np.ndarray) -> np.ndarray:
        """Generate a binary mask using the restored neural model."""
        validate_rgb_image(image)

        if image.shape[:2] != tuple(image_size):
            raise ValueError("Unexpected input image size.")

        images = image_to_tensor(image).to(device)
        probabilities = predict_probabilities(model, images)
        masks = predict_masks(probabilities, threshold=threshold)

        prediction = masks[0, 0].cpu().numpy()

        if prediction.shape != image.shape[:2]:
            raise ValueError("Neural prediction shape is invalid.")

        return prediction.astype(np.uint8)

    return predictor


def create_predictor(
    model_name: str,
    checkpoint_root: str | Path = "checkpoints",
    device: str | torch.device = "cpu",
    threshold: float = 0.5,
    seed: int = 42,
    image_size: tuple[int, int] = (256, 256),
) -> Callable[[np.ndarray], np.ndarray]:
    """Create a common predictor for any supported segmentation method."""
    if model_name in BASELINE_CONFIGURATIONS:
        return create_baseline_predictor(model_name, seed=seed)

    if model_name in NEURAL_EXPERIMENTS:
        return create_neural_predictor(
            model_name=model_name,
            checkpoint_root=checkpoint_root,
            device=device,
            threshold=threshold,
            image_size=image_size,
        )

    raise ValueError(f"Unsupported segmentation method: {model_name}")
