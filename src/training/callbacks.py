"""Checkpoint management and early stopping for segmentation training."""

import math
import os
import random
from pathlib import Path

import numpy as np
import torch


class EarlyStopping:
    """Stop training after consecutive epochs without improvement."""

    def __init__(self, patience: int = 7, min_delta: float = 0.0,mode: str = "max") -> None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience <= 0:
            raise ValueError("patience must be a positive integer")

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be finite and non-negative")

        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        """Update the monitored score and return whether it improved."""
        if not math.isfinite(score):
            raise ValueError("Monitored score must be finite")

        if self.best_score is None:
            improved = True
        elif self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1

        self.should_stop = self.counter >= self.patience

        return improved

    def state_dict(self) -> dict:
        """Return the serializable early stopping state."""
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the early stopping state."""
        self.patience = state["patience"]
        self.min_delta = state["min_delta"]
        self.mode = state["mode"]
        self.best_score = state["best_score"]
        self.counter = state["counter"]
        self.should_stop = state["should_stop"]


def capture_rng_state() -> dict:
    """Capture Python, NumPy, PyTorch and available CUDA RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict) -> None:
    """Restore previously captured random generator states."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())

    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(checkpoint: dict, path: str | Path) -> Path:
    """Save a checkpoint using atomic file replacement.

    Args:
        checkpoint: Serializable training state.
        path: Destination checkpoint path.

    Returns:
        Path to the saved checkpoint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    """Load a trusted checkpoint containing a complete training state.

    Args:
        path: Path to a trusted checkpoint file.
        map_location: Device mapping used during deserialization.

    Returns:
        Deserialized checkpoint dictionary.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If the loaded object is not a dictionary.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary")

    return checkpoint