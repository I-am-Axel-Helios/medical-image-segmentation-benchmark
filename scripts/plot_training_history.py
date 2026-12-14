import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.visualization import save_figure

REQUIRED_COLUMNS = [
    "epoch",
    "train_loss", "val_loss",
    "train_macro_dice", "val_macro_dice",
    "train_micro_dice", "val_micro_dice",
    "train_macro_iou", "val_macro_iou",
    "train_micro_iou", "val_micro_iou",
    "train_duration_seconds", "val_duration_seconds",
]


def load_training_history(history_path: str | Path) -> pd.DataFrame:
    """Load and validate a segmentation training history.

    Args:
        history_path: Path to the training history CSV file.

    Returns:
        Validated training history sorted by epoch.

    Raises:
        FileNotFoundError: If the history file does not exist.
        ValueError: If the history contains invalid or missing data.
    """
    history_path = Path(history_path)

    if not history_path.is_file():
        raise FileNotFoundError(history_path)

    history = pd.read_csv(history_path)
    if history.empty:
        raise ValueError("The trainig history is empty.")

    missing_columns = set(REQUIRED_COLUMNS) - set(history.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    history = history.sort_values("epoch").reset_index(drop=True)
    values = history[REQUIRED_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The training history contains non-finite values.")

    expected_epochs = np.arange(1, len(history) + 1)
    if not np.array_equal(history["epoch"].to_numpy(), expected_epochs):
        raise ValueError("Epochs must form a continuous sequence starting at 1.")

    metric_columns = [column for column in REQUIRED_COLUMNS if "dice" in column or "iou" in column]
    if not history[metric_columns].ge(0).all().all() or not history[metric_columns].le(1).all().all():
        raise ValueError("Dice and IoU values must be between 0 and 1.")

    non_negative_columns = ["train_loss", "val_loss", "train_duration_seconds", "val_duration_seconds"]
    if not history[non_negative_columns].ge(0).all().all():
        raise ValueError("Losses and durations must be non-negative.")

    return history


TRAIN_COLOR = "#2563eb"
VAL_COLOR = "#ea580c"
BEST_COLOR = "#16a34a"


def style_axis(ax, title: str, ylabel: str) -> None:
    """Apply consistent styling to a training history axis."""
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend()

def mark_best_epoch(ax, best_epoch: int) -> None:
    """Highlight the epoch with the best validation Macro Dice."""
    ax.axvline(best_epoch, color=BEST_COLOR, linestyle="--", alpha=0.8, label=f"Best epoch ({best_epoch})")

def plot_loss_curves(history: pd.DataFrame, best_epoch: int) -> plt.Figure:
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(history["epoch"], history["train_loss"], color=TRAIN_COLOR, linewidth=2, label="Training")
    ax.plot(history["epoch"], history["val_loss"], color=VAL_COLOR, linewidth=2, label="Validation")

    mark_best_epoch(ax, best_epoch)
    style_axis(ax, "Training and Validation Loss", "Loss")

    ax.set_ylim(bottom=0)

    fig.tight_layout()

    return fig

def plot_metric_curves(history: pd.DataFrame, metric: str, best_epoch: int) -> plt.Figure:
    """Plot macro and micro segmentation metric curves.

    Args:
        history: Validated training history.
        metric: Metric to visualize, either dice or iou.
        best_epoch: Epoch selected using validation Macro Dice.

    Returns:
        Figure containing macro and micro metric curves.

    Raises:
        ValueError: If the requested metric is unsupported.
    """
    if metric not in {"dice", "iou"}:
        raise ValueError(f"Unsupported metric: {metric}")

    metric_name = "Dice" if metric == "dice" else "IoU"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, aggregation in zip(axes, ["macro", "micro"]):
        train_column = f"train_{aggregation}_{metric}"
        val_column = f"val_{aggregation}_{metric}"

        ax.plot(history["epoch"], history[train_column], color=TRAIN_COLOR, linewidth=2, label="Training")
        ax.plot(history["epoch"], history[val_column], color=VAL_COLOR, linewidth=2, label="Validation")

        mark_best_epoch(ax, best_epoch)
        style_axis(ax, f"{aggregation.capitalize()} {metric_name}", metric_name)

        ax.set_ylim(0, 1)

    fig.suptitle(f"{metric_name} Evolution", fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig

def plot_generalization_gap(history: pd.DataFrame, best_epoch: int) -> plt.Figure:
    """Plot loss and Macro Dice gaps between training and validation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    loss_gap = history["val_loss"] - history["train_loss"]
    dice_gap = history["train_macro_dice"] - history["val_macro_dice"]

    axes[0].plot(history["epoch"], loss_gap, color="#7c3aed", linewidth=2, label="Validation - Training")
    axes[1].plot(history["epoch"], dice_gap, color="#7c3aed", linewidth=2, label="Training - Validation")

    for ax in axes:
        ax.axhline(0, color="gray", linestyle=":", linewidth=1)
        mark_best_epoch(ax, best_epoch)

    style_axis(axes[0], "Loss Gap", "Loss difference")
    style_axis(axes[1], "Macro Dice Gap", "Dice difference")

    fig.suptitle("Generalization Gap", fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig

def plot_epoch_duration(history: pd.DataFrame) -> plt.Figure:
    """Plot stacked training and validation durations per epoch."""
    fig, ax = plt.subplots(figsize=(12, 5))

    train_duration = history["train_duration_seconds"]
    val_duration = history["val_duration_seconds"]

    ax.bar(history["epoch"], train_duration, color=TRAIN_COLOR, label="Training")
    ax.bar(history["epoch"], val_duration, bottom=train_duration, color=VAL_COLOR, label="Validation")

    mean_duration = (train_duration + val_duration).mean()

    ax.axhline(mean_duration, color=BEST_COLOR, linestyle="--", label=f"Mean duration ({mean_duration:.2f} s)")

    style_axis(ax, "Computation Time per Epoch", "Duration (seconds)")

    ax.set_ylim(bottom=0)

    fig.tight_layout()

    return fig


def generate_training_figures(history: pd.DataFrame, output_dir: str | Path, dpi: int = 150,) -> dict[str, Path]:
    """Generate and save all training history figures.

    Args:
        history: Validated training history.
        output_dir: Destination directory for generated figures.
        dpi: Figure resolution in dots per inch.

    Returns:
        Mapping between figure names and saved file paths.

    Raises:
        ValueError: If the figure resolution is invalid.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("DPI must be a positive integer.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_epoch = int(history.loc[history["val_macro_dice"].idxmax(), "epoch"])

    figure_builders = {
        "loss_curves": lambda: plot_loss_curves(history, best_epoch),
        "dice_curves": lambda: plot_metric_curves(history, "dice", best_epoch),
        "iou_curves": lambda: plot_metric_curves(history, "iou", best_epoch),
        "generalization_gap": lambda: plot_generalization_gap(history, best_epoch),
        "epoch_duration": lambda: plot_epoch_duration(history),
    }

    saved_paths = {}

    for name, builder in figure_builders.items():
        figure = builder()

        try:
            output_path = output_dir / f"{name}.png"
            saved_paths[name] = save_figure(figure, output_path, dpi=dpi)

        finally:
            plt.close(figure)

    return saved_paths

def print_training_summary(history: pd.DataFrame) -> None:
    """Print the main convergence and computation statistics."""
    best_row = history.loc[history["val_macro_dice"].idxmax()]
    first_row = history.iloc[0]
    last_row = history.iloc[-1]

    train_duration = history["train_duration_seconds"].sum()
    val_duration = history["val_duration_seconds"].sum()
    total_duration = train_duration + val_duration

    print("\n--- TRAINING SUMMARY ---")
    print(f"Completed epochs: {len(history)}")
    print(f"Best epoch: {int(best_row['epoch'])}")
    print(f"Best validation Macro Dice: {best_row['val_macro_dice']:.6f}")
    print(f"Validation Micro Dice at best epoch: {best_row['val_micro_dice']:.6f}")
    print(f"Validation Macro IoU at best epoch: {best_row['val_macro_iou']:.6f}")
    print(f"Validation Micro IoU at best epoch: {best_row['val_micro_iou']:.6f}")
    print(f"Validation loss at best epoch: {best_row['val_loss']:.6f}")

    print("\n--- CONVERGENCE SUMMARY ---")
    print(f"Initial training loss: {first_row['train_loss']:.6f}")
    print(f"Final training loss: {last_row['train_loss']:.6f}")
    print(f"Initial validation loss: {first_row['val_loss']:.6f}")
    print(f"Final validation loss: {last_row['val_loss']:.6f}")

    dice_gain = last_row["val_macro_dice"] - first_row["val_macro_dice"]

    print(f"Validation Macro Dice gain: {dice_gain * 100:.2f} percentage points")

    print("\n--- COMPUTATION SUMMARY ---")
    print(f"Total training time: {train_duration:.2f} seconds")
    print(f"Total validation time: {val_duration:.2f} seconds")
    print(f"Total computation time: {total_duration:.2f} seconds")
    print(f"Mean epoch duration: {total_duration / len(history):.2f} seconds")



def parse_args() -> argparse.Namespace:
    """Parse training history visualization arguments."""
    parser = argparse.ArgumentParser(
        description="Generate medical image segmentation training figures."
    )

    parser.add_argument("--history", type=Path, required=True, help="Path to the training history CSV file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for generated figures.")
    parser.add_argument("--dpi", type=int, default=150, help="Figure resolution in dots per inch.")

    return parser.parse_args()


def main() -> None:
    """Run the training history visualization pipeline."""
    args = parse_args()

    history = load_training_history(args.history)

    print("--- VISUALIZATION CONFIGURATION ---")
    print(f"History file: {args.history}")
    print(f"Output directory: {args.output_dir}")
    print(f"Figure resolution: {args.dpi} DPI")
    print(f"Available epochs: {len(history)}")

    saved_paths = generate_training_figures(history=history, output_dir=args.output_dir, dpi=args.dpi)

    print("\n--- GENERATED FIGURES ---")

    for name, path in saved_paths.items():
        print(f"{name}: {path}")

    print_training_summary(history)

    print("\n--- FINAL CHECK ---")
    print(f"Generated figures: {len(saved_paths)}")
    print(f"Remaining open figures: {len(plt.get_fignums())}")
    print("Training history visualization completed successfully.")


if __name__ == "__main__":
    main()
