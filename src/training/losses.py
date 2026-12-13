"""Differentiable loss functions for binary image segmentation."""

import math

import torch
from torch import nn


def _validate_inputs(logits: torch.Tensor, target: torch.Tensor) -> None:
    """Validate the structure of binary segmentation tensors."""
    if not isinstance(logits, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("logits and target must be tensors")

    if logits.ndim != 4 or target.ndim != 4:
        raise ValueError("logits and target must be four-dimensional tensors")

    if logits.shape != target.shape:
        raise ValueError("logits and target must have identical shapes")

    if logits.shape[1] != 1:
        raise ValueError("Binary segmentation requires one output channel")

    if logits.numel() == 0:
        raise ValueError("logits and target must not be empty")

    if not logits.is_floating_point() or not target.is_floating_point():
        raise TypeError("logits and target must be floating-point tensors")

    if logits.device != target.device:
        raise ValueError("logits and target must be on the same device")


class SoftDiceLoss(nn.Module):
    """Compute the mean soft Dice loss for binary segmentation."""

    def __init__(self, epsilon: float = 1e-6) -> None:
        super().__init__()

        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise ValueError("epsilon must be a positive finite number")

        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be a positive finite number")

        self.epsilon = float(epsilon)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the image-wise soft Dice loss from raw logits.

        Args:
            logits: Raw predictions of shape (B, 1, H, W).
            target: Binary floating-point masks of the same shape.

        Returns:
            Scalar Dice loss averaged over the batch.
        """
        _validate_inputs(logits, target)

        dtype = torch.promote_types(logits.dtype, target.dtype)

        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32

        probabilities = torch.sigmoid(logits.to(dtype=dtype))
        target = target.to(dtype=dtype)

        probabilities = probabilities.flatten(start_dim=1)
        target = target.flatten(start_dim=1)

        intersection = (probabilities * target).sum(dim=1)
        predicted_sum = probabilities.sum(dim=1)
        target_sum = target.sum(dim=1)

        dice = (2.0 * intersection + self.epsilon) / (predicted_sum + target_sum + self.epsilon)

        return (1.0 - dice).mean()


class BCEDiceLoss(nn.Module):
    """Combine binary cross-entropy and image-wise soft Dice loss."""

    def __init__(self, alpha: float = 0.5, epsilon: float = 1e-6) -> None:
        super().__init__()

        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise ValueError("alpha must be a finite number between 0 and 1")

        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be a finite number between 0 and 1")

        self.alpha = float(alpha)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(epsilon=epsilon)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the weighted combination of BCE and Dice losses.

        Args:
            logits: Raw predictions of shape (B, 1, H, W).
            target: Binary floating-point masks of the same shape.

        Returns:
            Scalar weighted segmentation loss.
        """
        _validate_inputs(logits, target)

        if self.alpha == 0.0:
            return self.dice(logits, target)

        if self.alpha == 1.0:
            return self.bce(logits, target)

        bce_loss = self.bce(logits, target)
        dice_loss = self.dice(logits, target)

        return self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss
