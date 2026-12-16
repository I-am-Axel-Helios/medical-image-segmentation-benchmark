"""Reproducible image corruptions for segmentation robustness evaluation."""

import hashlib

import cv2
import numpy as np


CORRUPTION_LEVELS = {
    "gaussian_noise": {
        "mild": 0.02,
        "moderate": 0.05,
        "severe": 0.10,
    },
    "gaussian_blur": {
        "mild": 0.5,
        "moderate": 1.5,
        "severe": 3.0,
    },
    "brightness": {
        "mild": 0.85,
        "moderate": 0.65,
        "severe": 0.45,
    },
    "contrast": {
        "mild": 0.85,
        "moderate": 0.65,
        "severe": 0.45,
    },
}


def validate_image(image: np.ndarray) -> None:
    """Validate an RGB uint8 image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (H, W, 3).")

    if image.size == 0:
        raise ValueError("Image must not be empty.")

    if image.dtype != np.uint8:
        raise TypeError("Image must have dtype uint8.")


def derive_image_seed(
    image_id: str,
    corruption: str,
    severity: str,
    seed: int = 42,
) -> int:
    """Derive a deterministic seed for an image corruption."""
    payload = f"{seed}:{image_id}:{corruption}:{severity}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()

    return int.from_bytes(digest[:8], byteorder="little")


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Clip and convert a normalized image to uint8."""
    return np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def gaussian_noise(
    image: np.ndarray,
    sigma: float,
    seed: int = 42,
) -> np.ndarray:
    """Add Gaussian noise to an RGB image."""
    validate_image(image)

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Sigma must be finite and non-negative.")

    normalized = image.astype(np.float32) / 255.0
    generator = np.random.default_rng(seed)
    noise = generator.normal(0.0, sigma, size=image.shape)

    return to_uint8(normalized + noise)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian blur without changing image dimensions."""
    validate_image(image)

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma must be finite and positive.")

    return cv2.GaussianBlur(
        image,
        ksize=(0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT_101,
    )


def reduce_brightness(
    image: np.ndarray,
    factor: float,
) -> np.ndarray:
    """Reduce image brightness by intensity scaling."""
    validate_image(image)

    if not np.isfinite(factor) or not 0.0 <= factor <= 1.0:
        raise ValueError("Factor must be between zero and one.")

    normalized = image.astype(np.float32) / 255.0

    return to_uint8(normalized * factor)


def reduce_contrast(
    image: np.ndarray,
    factor: float,
) -> np.ndarray:
    """Reduce contrast around the global mean intensity."""
    validate_image(image)

    if not np.isfinite(factor) or not 0.0 <= factor <= 1.0:
        raise ValueError("Factor must be between zero and one.")

    normalized = image.astype(np.float32) / 255.0
    mean_intensity = normalized.mean()

    return to_uint8(mean_intensity + factor * (normalized - mean_intensity))


def apply_corruption(
    image: np.ndarray,
    corruption: str,
    severity: str,
    image_id: str,
    seed: int = 42,
) -> np.ndarray:
    """Apply a predefined corruption to an RGB image.

    Args:
        image: RGB uint8 image.
        corruption: Name of the corruption.
        severity: Mild, moderate or severe.
        image_id: Unique image identifier.
        seed: Global reproducibility seed.

    Returns:
        Corrupted RGB uint8 image with unchanged dimensions.

    Raises:
        ValueError: If the corruption or severity is unsupported.
    """
    validate_image(image)

    if corruption not in CORRUPTION_LEVELS:
        raise ValueError(f"Unsupported corruption: {corruption}")

    if severity not in CORRUPTION_LEVELS[corruption]:
        raise ValueError(f"Unsupported severity: {severity}")

    parameter = CORRUPTION_LEVELS[corruption][severity]

    if corruption == "gaussian_noise":
        image_seed = derive_image_seed(image_id, corruption, severity, seed)
        return gaussian_noise(image, parameter, image_seed)

    if corruption == "gaussian_blur":
        return gaussian_blur(image, parameter)

    if corruption == "brightness":
        return reduce_brightness(image, parameter)

    return reduce_contrast(image, parameter)