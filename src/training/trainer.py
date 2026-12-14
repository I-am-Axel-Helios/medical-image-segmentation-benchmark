"""Reusable training and validation engine for binary segmentation."""

import math
import time

from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_metrics_from_counts
from src.training.callbacks import EarlyStopping, capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint


class EpochAccumulator:
    """Accumulate losses and segmentation metrics across an epoch."""

    def __init__(self, threshold: float = 0.5) -> None:
        if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be strictly between 0 and 1")

        self.threshold = threshold
        self.num_samples = 0
        self.num_batches = 0
        self.loss_sum = 0.0
        self.macro_sums = {}
        self.total_counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor, loss: float) -> None:
        """Accumulate batch loss and per-image segmentation metrics.

        Args:
            logits: Raw model outputs of shape (B, 1, H, W).
            targets: Binary target masks matching the logits shape.
            loss: Scalar mean loss for the current batch.
        """
        if logits.shape != targets.shape:
            raise ValueError("Logits and targets must have identical shapes")

        if logits.ndim != 4 or logits.shape[1] != 1 or logits.numel() == 0:
            raise ValueError("Expected non-empty tensors of shape (B, 1, H, W)")

        if not math.isfinite(loss):
            raise ValueError("Loss must be finite")

        batch_size = logits.shape[0]

        predictions = torch.sigmoid(logits.detach().float()) >= self.threshold
        targets = targets.detach() >= 0.5

        predictions = predictions.flatten(start_dim=1)
        targets = targets.flatten(start_dim=1)

        tp = (predictions & targets).sum(dim=1)
        tn = (~predictions & ~targets).sum(dim=1)
        fp = (predictions & ~targets).sum(dim=1)
        fn = (~predictions & targets).sum(dim=1)

        batch_counts = torch.stack((tp, tn, fp, fn), dim=1).cpu().tolist()

        for tp_value, tn_value, fp_value, fn_value in batch_counts:
            counts = {
                "tp": tp_value,
                "tn": tn_value,
                "fp": fp_value,
                "fn": fn_value,
            }

            metrics = compute_metrics_from_counts(**counts)

            for name, value in metrics.items():
                self.macro_sums[name] = self.macro_sums.get(name, 0.0) + value

            for name, value in counts.items():
                self.total_counts[name] += value

        self.loss_sum += loss * batch_size
        self.num_samples += batch_size
        self.num_batches += 1

    def compute(self) -> dict[str, float | int]:
        """Return sample-weighted loss and macro/micro segmentation metrics."""
        if self.num_samples == 0:
            raise ValueError("Cannot compute metrics for an empty epoch")

        results = {
            "loss": self.loss_sum / self.num_samples,
            "num_samples": self.num_samples,
            "num_batches": self.num_batches,
        }

        for name, value in self.macro_sums.items():
            results[f"macro_{name}"] = value / self.num_samples

        micro_metrics = compute_metrics_from_counts(**self.total_counts)

        for name, value in micro_metrics.items():
            results[f"micro_{name}"] = value

        results.update(self.total_counts)

        return results


def train_one_epoch(
    model: nn.Module, dataloader: DataLoader,
    criterion: nn.Module, optimizer: Optimizer,
    device: torch.device, scaler: torch.amp.GradScaler | None = None,
    amp: bool = False, threshold: float = 0.5
) -> dict[str, float | int]:
    """Train a binary segmentation model for one epoch.

    Args:
        model: Segmentation model returning raw logits.
        dataloader: Training DataLoader.
        criterion: Differentiable segmentation loss.
        optimizer: Optimizer responsible for parameter updates.
        device: Device used for model computation.
        scaler: Optional persistent gradient scaler for CUDA AMP.
        amp: Whether to enable CUDA mixed precision.
        threshold: Probability threshold used for segmentation metrics.

    Returns:
        Epoch loss, segmentation metrics, sample counts and duration.

    Raises:
        FloatingPointError: If a non-finite loss is encountered.
        ValueError: If CUDA AMP is enabled without an active gradient scaler.
    """
    device = torch.device(device)
    use_amp = amp and device.type == "cuda"

    if use_amp and (scaler is None or not scaler.is_enabled()):
        raise ValueError("CUDA AMP requires an enabled gradient scaler")

    model.train()

    accumulator = EpochAccumulator(threshold=threshold)
    start_time = time.perf_counter()

    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        masks = batch["mask"].to(device, non_blocking=device.type == "cuda")

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)

        loss = criterion(logits.float(), masks.float())
        loss_value = loss.detach().item()

        if not math.isfinite(loss_value):
            raise FloatingPointError("Non-finite training loss encountered")

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        accumulator.update(logits, masks, loss_value)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    results = accumulator.compute()
    results["duration_seconds"] = time.perf_counter() - start_time

    return results


@torch.inference_mode()
def validate_one_epoch(
    model: nn.Module, dataloader: DataLoader,
    criterion: nn.Module, device: torch.device,
    amp: bool = False, threshold: float = 0.5
) -> dict[str, float | int]:
    """Evaluate a binary segmentation model without updating its parameters.

    Args:
        model: Segmentation model returning raw logits.
        dataloader: Validation DataLoader.
        criterion: Segmentation loss used for evaluation.
        device: Device used for model computation.
        amp: Whether to enable CUDA mixed precision.
        threshold: Probability threshold used for segmentation metrics.

    Returns:
        Epoch loss, segmentation metrics, sample counts and duration.

    Raises:
        FloatingPointError: If a non-finite loss is encountered.
    """
    device = torch.device(device)
    use_amp = amp and device.type == "cuda"

    model.eval()

    accumulator = EpochAccumulator(threshold=threshold)
    start_time = time.perf_counter()

    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        masks = batch["mask"].to(device, non_blocking=device.type == "cuda")

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)

        loss = criterion(logits.float(), masks.float())
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            raise FloatingPointError("Non-finite validation loss encountered")

        accumulator.update(logits, masks, loss_value)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    results = accumulator.compute()
    results["duration_seconds"] = time.perf_counter() - start_time

    return results


def fit(
    model: nn.Module,
    train_loader: DataLoader, val_loader: DataLoader,
    criterion: nn.Module, optimizer: Optimizer,
    device: torch.device, epochs: int,
    checkpoint_dir: str | Path, config: dict,
    amp: bool = False, threshold: float = 0.5,
    patience: int = 7, min_delta: float = 0.0,
    monitor: str = "macro_dice", resume_from: str | Path | None = None,
) -> list[dict]:
    """Train and validate a segmentation model across multiple epochs.

    Args:
        model: Segmentation model returning raw logits.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        criterion: Differentiable segmentation loss.
        optimizer: Optimizer responsible for parameter updates.
        device: Device used for model computation.
        epochs: Maximum total number of training epochs.
        checkpoint_dir: Directory containing training checkpoints.
        config: Experiment configuration stored in checkpoints.
        amp: Whether to enable CUDA mixed precision.
        threshold: Probability threshold for segmentation metrics.
        patience: Number of epochs tolerated without improvement.
        min_delta: Minimum monitored score improvement.
        monitor: Validation metric used for model selection.
        resume_from: Optional checkpoint path for resuming training.

    Returns:
        Complete training and validation history.

    Raises:
        ValueError: If the training configuration is invalid.
        KeyError: If the monitored metric is unavailable.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")

    device = torch.device(device)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    criterion.to(device)

    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mode = "min" if monitor == "loss" else "max"
    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta, mode=mode)

    history = []
    start_epoch = 1

    loaders = {
        "train": train_loader,
        "val": val_loader,
    }

    if resume_from is not None:
        checkpoint = load_checkpoint(resume_from, map_location="cpu")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        early_stopping.load_state_dict(checkpoint["early_stopping_state"])

        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1

        for name, loader in loaders.items():
            generator_state = checkpoint["dataloader_rng_states"].get(name)

            if loader.generator is not None and generator_state is not None:
                loader.generator.set_state(generator_state.cpu())

        restore_rng_state(checkpoint["rng_state"])

        print(f"Checkpoint restored: {resume_from}")
        print(f"Resuming training at epoch {start_epoch}")

    if early_stopping.should_stop:
        print("Early stopping was already triggered in the restored checkpoint.")
        return history

    if start_epoch > epochs:
        print("Requested number of epochs already completed.")
        return history

    for epoch in range(start_epoch, epochs + 1):
        train_results = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            amp=use_amp,
            threshold=threshold,
        )

        val_results = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            amp=use_amp,
            threshold=threshold,
        )

        if monitor not in val_results:
            raise KeyError(f"Unknown validation metric: {monitor}")

        score = float(val_results[monitor])
        improved = early_stopping.step(score)

        epoch_results = {"epoch": epoch}

        epoch_results.update({f"train_{name}": value for name, value in train_results.items()})
        epoch_results.update({f"val_{name}": value for name, value in val_results.items()})

        epoch_results["learning_rate"] = optimizer.param_groups[0]["lr"]
        epoch_results["improved"] = improved
        epoch_results["best_score"] = early_stopping.best_score
        epoch_results["early_stopping_counter"] = early_stopping.counter

        history.append(epoch_results)

        dataloader_rng_states = {
            name: loader.generator.get_state() if loader.generator is not None else None
            for name, loader in loaders.items()
        }

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "early_stopping_state": early_stopping.state_dict(),
            "best_score": early_stopping.best_score,
            "history": history,
            "rng_state": capture_rng_state(),
            "dataloader_rng_states": dataloader_rng_states,
            "config": config,
        }

        if improved:
            save_checkpoint(checkpoint, checkpoint_dir / "best.pt")

        save_checkpoint(checkpoint, checkpoint_dir / "last.pt")

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Train Loss: {train_results['loss']:.4f} | "
            f"Val Loss: {val_results['loss']:.4f} | "
            f"Train Dice: {train_results['macro_dice']:.4f} | "
            f"Val Dice: {val_results['macro_dice']:.4f} | "
            f"Best: {early_stopping.best_score:.4f} | "
            f"Patience: {early_stopping.counter}/{early_stopping.patience}"
        )

        if improved:
            print("  New best checkpoint saved.")

        if early_stopping.should_stop:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    return history
