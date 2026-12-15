"""Shared image processing utilities for segmentation pipelines."""

import cv2
import numpy as np


def resize_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Resize an RGB image and its corresponding segmentation mask.

    Args:
        image: RGB uint8 array of shape (H, W, 3).
        mask: Grayscale or binary uint8 array of shape (H, W).
        image_size: Target spatial dimensions as (height, width).

    Returns:
        Resized image and mask with their original data types.

    Raises:
        TypeError: If input arrays or data types are invalid.
        ValueError: If input shapes or target dimensions are invalid.
    """
    if not isinstance(image, np.ndarray) or not isinstance(mask, np.ndarray):
        raise TypeError("image and mask must be NumPy arrays")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")

    if mask.ndim != 2:
        raise ValueError("mask must have shape (H, W)")

    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask spatial dimensions must match")

    if image.size == 0 or mask.size == 0:
        raise ValueError("image and mask must not be empty")

    if image.dtype != np.uint8 or mask.dtype != np.uint8:
        raise TypeError("image and mask must have dtype uint8")

    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise ValueError("image_size must contain height and width")

    if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in image_size):
        raise ValueError("Image dimensions must be positive integers")

    height, width = image_size

    resized_image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    resized_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    return resized_image, resized_mask