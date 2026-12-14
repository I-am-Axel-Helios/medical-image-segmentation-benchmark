"""Paired image and mask transformations for binary segmentation."""

import math
import random

import cv2
import numpy as np
import torch


class SegmentationTransform:
    """Prepare RGB images and binary masks for segmentation models."""

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        training: bool = False,
        horizontal_flip_probability: float = 0.5,
        vertical_flip_probability: float = 0.5,
        brightness_limit: float = 0.15,
        contrast_limit: float = 0.15,
    ) -> None:
        if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
            raise ValueError("image_size must contain height and width")

        if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in image_size):
            raise ValueError("Image dimensions must be positive integers")

        if not isinstance(training, bool):
            raise TypeError("training must be a boolean")

        parameters = {
            "horizontal_flip_probability": horizontal_flip_probability,
            "vertical_flip_probability": vertical_flip_probability,
            "brightness_limit": brightness_limit,
            "contrast_limit": contrast_limit,
        }

        for name, value in parameters.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number between 0 and 1")

            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite number between 0 and 1")

        self.image_size = tuple(image_size)
        self.training = training
        self.horizontal_flip_probability = horizontal_flip_probability
        self.vertical_flip_probability = vertical_flip_probability
        self.brightness_limit = brightness_limit
        self.contrast_limit = contrast_limit

    @staticmethod
    def _validate_inputs(image: np.ndarray, mask: np.ndarray) -> None:
        """Validate image and mask shapes and data types."""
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

    def _resize(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resize an image and its mask using appropriate interpolation."""
        height, width = self.image_size

        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        return image, mask

    def _augment_geometry(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply synchronized random flips to the image and mask."""
        if random.random() < self.horizontal_flip_probability:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)

        if random.random() < self.vertical_flip_probability:
            image = cv2.flip(image, 0)
            mask = cv2.flip(mask, 0)

        return image, mask

    def _augment_photometry(self, image: np.ndarray) -> np.ndarray:
        """Apply random brightness and contrast variations."""
        brightness = random.uniform(-self.brightness_limit, self.brightness_limit)
        contrast = random.uniform(1.0 - self.contrast_limit, 1.0 + self.contrast_limit)

        image = image.astype(np.float32)
        image = (image - 127.5) * contrast + 127.5
        image = image + brightness * 255.0

        return np.clip(image, 0, 255).astype(np.uint8)

    @staticmethod
    def _to_tensors(image: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert an RGB image and binary mask into float32 tensors."""
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        mask = np.ascontiguousarray(mask > 127, dtype=np.float32)

        image_tensor = torch.from_numpy(image).float() / 255.0
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)

        return image_tensor, mask_tensor

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform a paired RGB image and grayscale segmentation mask.

        Args:
            image: RGB uint8 array of shape (H, W, 3).
            mask: Grayscale uint8 array of shape (H, W), encoded in [0, 255].

        Returns:
            Image tensor of shape (3, H_out, W_out) and binary mask
            tensor of shape (1, H_out, W_out).

        Raises:
            TypeError: If input types are invalid.
            ValueError: If input shapes are incompatible.
        """
        self._validate_inputs(image, mask)

        image, mask = self._resize(image, mask)

        if self.training:
            image, mask = self._augment_geometry(image, mask)
            image = self._augment_photometry(image)

        return self._to_tensors(image, mask)
