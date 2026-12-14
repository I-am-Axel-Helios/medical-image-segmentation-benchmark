from pathlib import Path
from time import perf_counter

import torch
import numpy as np
import pandas as pd

from torch import nn

from src.models.unet import UNet
from src.training.callbacks import load_checkpoint
from src.datasets.dataset import KvasirSegDataset
from src.evaluation.evaluator import aggregate_segmentation_metrics
from src.evaluation.metrics import compute_confusion_counts, compute_metrics_from_counts


def load_trained_model(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Reconstruct a trained segmentation model from a checkpoint.

    Args:
        checkpoint_path: Path to the saved training checkpoint.
        device: Device used for model inference.

    Returns:
        A tuple containing the restored model in evaluation mode
        and its training configuration.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If the model architecture is unsupported.
        KeyError: If required checkpoint fields are missing.
        RuntimeError: If the model weights cannot be restored.
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device(device)

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")

    config = checkpoint["config"]
    model_config = config["model"]
    model_name = model_config["name"]

    if model_name == "unet":
        model = UNet(
            in_channels=model_config["in_channels"],
            out_channels=model_config["out_channels"],
            base_channels=model_config["base_channels"],
        )
    else:
        raise ValueError(f"Unsupported model architecture: {model_name}")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    model = model.to(device)
    model.eval()

    return model, config

@torch.inference_mode()
def predict_probabilities(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Generate probability maps from a batch of images.

    Args:
        model: Trained binary segmentation model.
        images: Input tensor of shape (B, C, H, W).

    Returns:
        Probability tensor of shape (B, 1, H, W).

    Raises:
        ValueError: If input or output dimensions are invalid.
        RuntimeError: If model outputs contain non-finite values.
    """
    if images.ndim != 4:
        raise ValueError("Images must have shape (B, C, H, W).")

    if images.shape[0] == 0:
        raise ValueError("The image batch must not be empty.")

    model.eval()

    device = next(model.parameters()).device
    images = images.to(device=device, dtype=torch.float32)

    logits = model(images)

    expected_shape = (images.shape[0], 1, images.shape[2], images.shape[3])

    if logits.shape != expected_shape:
        raise ValueError(f"Unexpected output shape: {tuple(logits.shape)}.")

    if not torch.isfinite(logits).all():
        raise RuntimeError("Model outputs contain non-finite values.")

    probabilities = torch.sigmoid(logits.float())

    return probabilities

def predict_masks(probabilities: torch.Tensor, threshold: float = 0.5,) -> torch.Tensor:
    """Convert probability maps into binary segmentation masks.

    Args:
        probabilities: Probability tensor of shape (B, 1, H, W).
        threshold: Probability threshold used for segmentation.

    Returns:
        Binary masks represented as uint8 tensors.

    Raises:
        ValueError: If probabilities or threshold are invalid.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if probabilities.ndim != 4 or probabilities.shape[1] != 1:
        raise ValueError("Probabilities must have shape (B, 1, H, W).")

    if probabilities.numel() == 0:
        raise ValueError("Probability maps must not be empty.")

    if not torch.isfinite(probabilities).all():
        raise ValueError("Probabilities must contain finite values.")

    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("Probabilities must be between 0 and 1.")

    masks = (probabilities >= threshold).to(torch.uint8)

    return masks

def evaluate_model(model: nn.Module, dataset: KvasirSegDataset, threshold: float = 0.5, warmup_iterations: int = 3) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Evaluate a trained segmentation model on a complete dataset.

    Args:
        model: Trained binary segmentation model.
        dataset: Dataset containing images and ground truth masks.
        threshold: Probability threshold used for segmentation.
        warmup_iterations: Number of untimed warmup predictions.

    Returns:
        A tuple containing per-image evaluation results and
        aggregated segmentation metrics.

    Raises:
        ValueError: If the dataset is empty or evaluation parameters
            are invalid.
    """
    if len(dataset) == 0:
        raise ValueError("The evaluation dataset must not be empty.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if not isinstance(warmup_iterations, int) or warmup_iterations < 0:
        raise ValueError("Warmup iterations must be a non-negative integer.")

    model.eval()
    device = next(model.parameters()).device

    results = []

    # Warm up the inference pipeline
    if warmup_iterations > 0:
        warmup_image = dataset[0]["image"].unsqueeze(0)

        for _ in range(warmup_iterations):
            probabilities = predict_probabilities(model, warmup_image)
            predict_masks(probabilities, threshold)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Evaluate each image independently
    for sample in dataset:
        image = sample["image"].unsqueeze(0)
        target = sample["mask"][0].cpu().numpy().astype(np.uint8)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start_time = perf_counter()

        probabilities = predict_probabilities(model, image)
        prediction = predict_masks(probabilities, threshold)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        inference_time_ms = (perf_counter() - start_time) * 1000.0

        prediction = prediction[0, 0].cpu().numpy()

        counts = compute_confusion_counts(prediction, target)
        metrics = compute_metrics_from_counts(**counts)

        result = {
            "image_id": sample["image_id"],
            "height": target.shape[0],
            "width": target.shape[1],
            "target_positive_ratio": float(target.mean()),
            "prediction_positive_ratio": float(prediction.mean()),
            **counts,
            **metrics,
            "inference_time_ms": inference_time_ms,
        }

        results.append(result)

    per_image_results = pd.DataFrame(results)
    summary = aggregate_segmentation_metrics(per_image_results)

    return per_image_results, summary