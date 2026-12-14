"""DataLoader construction for reproducible segmentation experiments."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.dataset import KvasirSegDataset
from src.datasets.transforms import SegmentationTransform


def seed_worker(worker_id: int) -> None:
    """Initialize Python and NumPy random generators in a DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)

    random.seed(worker_seed)
    np.random.seed(worker_seed)


def create_dataloaders(
    root_dir: str | Path = ".",
    image_size: tuple[int, int] = (256, 256),
    batch_size: int = 8,
    num_workers: int = 0,
    pin_memory: bool = False,
    augment_train: bool = True,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Create training, validation and test DataLoaders.

    Args:
        root_dir: Project root containing the dataset and split CSV files.
        image_size: Output image height and width.
        batch_size: Number of samples per batch.
        num_workers: Number of additional data loading processes.
        pin_memory: Whether to use pinned CPU memory.
        augment_train: Whether to enable training augmentations.
        seed: Base seed for DataLoader random generators.

    Returns:
        Dictionary containing train, val and test DataLoaders.

    Raises:
        ValueError: If numerical configuration parameters are invalid.
        TypeError: If boolean configuration parameters are invalid.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")

    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 3:
        raise ValueError("seed must be an integer between 0 and 2**32 - 3")

    if not isinstance(pin_memory, bool):
        raise TypeError("pin_memory must be a boolean")

    if not isinstance(augment_train, bool):
        raise TypeError("augment_train must be a boolean")

    dataloaders = {}

    for offset, split in enumerate(("train", "val", "test")):
        is_training = split == "train"

        transform = SegmentationTransform(
            image_size=image_size,
            training=is_training and augment_train,
        )

        dataset = KvasirSegDataset(
            split=split,
            root_dir=root_dir,
            transform=transform,
        )

        generator = torch.Generator()
        generator.manual_seed(seed + offset)

        dataloaders[split] = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=is_training,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=num_workers > 0,
        )

    return dataloaders
