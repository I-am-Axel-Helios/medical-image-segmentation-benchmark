"""Dataset preparation for segmentation robustness experiments."""

from pathlib import Path

import numpy as np
import torch

from src.datasets.dataset import KvasirSegDataset
from src.datasets.transforms import SegmentationTransform


def tensor_to_rgb(image: torch.Tensor) -> np.ndarray:
    """Restore a normalized CHW image as an RGB uint8 array."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Image tensor must have shape (3, H, W).")

    if not torch.isfinite(image).all():
        raise ValueError("Image tensor contains non-finite values.")

    if image.min().item() < 0.0 or image.max().item() > 1.0:
        raise ValueError("Image tensor must be normalized to [0, 1].")

    array = image.detach().cpu().numpy().transpose(1, 2, 0)
    array = np.rint(array * 255.0).astype(np.uint8)

    return np.ascontiguousarray(array)


def tensor_to_binary_mask(mask: torch.Tensor) -> np.ndarray:
    """Convert a binary mask tensor into a two-dimensional array."""
    if mask.ndim != 3 or mask.shape[0] != 1:
        raise ValueError("Mask tensor must have shape (1, H, W).")

    array = mask.detach().cpu().numpy()[0]

    if not np.isin(array, [0, 1]).all():
        raise ValueError("Reference mask must be binary.")

    return np.ascontiguousarray(array.astype(np.uint8))


def load_robustness_samples(
    root_dir: str | Path = ".",
    split: str = "test",
    image_size: tuple[int, int] = (256, 256),
    limit: int | None = None,
) -> list[dict]:
    """Load resized images and unchanged binary reference masks.

    Args:
        root_dir: Project directory containing the dataset.
        split: Dataset split to evaluate.
        image_size: Target spatial dimensions.
        limit: Optional maximum number of samples for smoke tests.

    Returns:
        List of dictionaries containing images, masks and image IDs.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split: {split}")

    if limit is not None and limit <= 0:
        raise ValueError("Sample limit must be positive.")

    transform = SegmentationTransform(
        image_size=image_size,
        training=False,
    )

    dataset = KvasirSegDataset(
        split=split,
        root_dir=root_dir,
        transform=transform,
    )

    sample_count = len(dataset)

    if limit is not None:
        sample_count = min(sample_count, limit)

    samples = []

    for index in range(sample_count):
        sample = dataset[index]

        samples.append({
            "image_id": sample["image_id"],
            "image": tensor_to_rgb(sample["image"]),
            "mask": tensor_to_binary_mask(sample["mask"]),
        })

    if not samples:
        raise ValueError("No robustness samples were loaded.")

    image_ids = [sample["image_id"] for sample in samples]

    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Duplicate image IDs detected.")

    return samples
