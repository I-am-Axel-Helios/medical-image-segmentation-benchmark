"""Visualization utilities for comparative segmentation benchmarks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = (
    "Otsu",
    "K-means",
    "U-Net",
    "DeepLabV3+",
    "SegFormer",
)

MODEL_COLORS = {
    "Otsu": "#94A3B8",
    "K-means": "#64748B",
    "U-Net": "#2563EB",
    "DeepLabV3+": "#16A34A",
    "SegFormer": "#9333EA",
}

METRIC_LABELS = {
    "macro_dice": "Macro Dice",
    "micro_dice": "Micro Dice",
    "macro_iou": "Macro IoU",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
    "macro_specificity": "Macro Specificity",
    "macro_balanced_accuracy": "Macro Balanced Accuracy",
}


def get_ordered_results(dataframe: pd.DataFrame, split: str) -> pd.DataFrame:
    """Return results for a split in canonical model order."""
    if split not in {"val", "test"}:
        raise ValueError(f"Unsupported split: {split}.")

    results = dataframe.loc[dataframe["split"].eq(split)].copy()

    if results["model"].duplicated().any():
        raise ValueError(f"{split}: duplicate model results.")

    if set(results["model"]) != set(MODEL_ORDER):
        raise ValueError(f"{split}: incomplete benchmark results.")

    return results.set_index("model").loc[list(MODEL_ORDER)].reset_index()


def configure_axis(ax: plt.Axes, title: str, ylabel: str) -> None:
    """Apply consistent styling to a benchmark axis."""
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def annotate_bars(ax: plt.Axes, bars, decimals: int = 2, suffix: str = "") -> None:
    """Display numerical values above or below bars."""
    labels = [f"{bar.get_height():.{decimals}f}{suffix}" for bar in bars]

    ax.bar_label(bars, labels=labels, padding=4, fontsize=9)


def plot_metric_comparison(summary: pd.DataFrame, metric: str, split: str = "test") -> plt.Figure:
    """Compare a segmentation metric across all benchmark methods."""
    if metric not in METRIC_LABELS:
        raise ValueError(f"Unsupported metric: {metric}.")

    results = get_ordered_results(summary, split)

    values = results[metric].to_numpy() * 100
    colors = [MODEL_COLORS[model] for model in results["model"]]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.bar(results["model"], values, color=colors, width=0.65)

    configure_axis(ax, f"{METRIC_LABELS[metric]} comparison — {split}", "Score (%)")
    annotate_bars(ax, bars, suffix="%")

    ax.set_ylim(0, 110)

    fig.tight_layout()

    return fig


def plot_validation_test_comparison(summary: pd.DataFrame) -> plt.Figure:
    """Compare validation and test Macro Dice scores."""
    validation = get_ordered_results(summary, "val")
    test = get_ordered_results(summary, "test")

    positions = np.arange(len(MODEL_ORDER))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    validation_bars = ax.bar(
        positions - width / 2,
        validation["macro_dice"] * 100,
        width,
        label="Validation",
        color="#94A3B8",
    )

    test_bars = ax.bar(
        positions + width / 2,
        test["macro_dice"] * 100,
        width,
        label="Test",
        color="#2563EB",
    )

    annotate_bars(ax, validation_bars, decimals=1)
    annotate_bars(ax, test_bars, decimals=1)

    configure_axis(ax, "Validation and test Macro Dice", "Macro Dice (%)")

    ax.set_xticks(positions, MODEL_ORDER)
    ax.set_ylim(0, 110)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_dice_distributions(per_image: pd.DataFrame, split: str = "test") -> plt.Figure:
    """Visualize per-image Dice distributions using boxplots."""
    results = per_image.loc[per_image["split"].eq(split)]

    distributions = [
        results.loc[results["model"].eq(model), "dice"].to_numpy() * 100
        for model in MODEL_ORDER
    ]

    if any(len(values) == 0 for values in distributions):
        raise ValueError(f"{split}: missing Dice distributions.")

    fig, ax = plt.subplots(figsize=(11, 6))

    boxplot = ax.boxplot(
        distributions,
        patch_artist=True,
        showmeans=True,
        medianprops={"color": "black", "linewidth": 1.5},
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 5,
        },
    )

    for patch, model in zip(boxplot["boxes"], MODEL_ORDER):
        patch.set_facecolor(MODEL_COLORS[model])
        patch.set_alpha(0.65)

    ax.set_xticks(np.arange(1, len(MODEL_ORDER) + 1), MODEL_ORDER)
    ax.set_ylim(-3, 103)

    configure_axis(ax, f"Per-image Dice distributions — {split}", "Dice (%)")

    fig.tight_layout()

    return fig


def plot_stratum_comparison(strata: pd.DataFrame, split: str = "test") -> plt.Figure:
    """Compare Macro Dice across lesion-size strata."""
    results = strata.loc[strata["split"].eq(split)]

    pivot = results.pivot(
        index="model",
        columns="stratum",
        values="macro_dice",
    ).reindex(index=MODEL_ORDER, columns=[0, 1, 2, 3])

    if pivot.isna().any().any():
        raise ValueError(f"{split}: incomplete stratum comparison.")

    fig, ax = plt.subplots(figsize=(11, 6))

    for model in MODEL_ORDER:
        ax.plot(
            [0, 1, 2, 3],
            pivot.loc[model].to_numpy() * 100,
            marker="o",
            markersize=7,
            linewidth=2,
            color=MODEL_COLORS[model],
            label=model,
        )

    configure_axis(ax, f"Segmentation performance by lesion size — {split}", "Macro Dice (%)")

    ax.set_xlabel("Original lesion-size stratum")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 100)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_inference_latency(efficiency: pd.DataFrame, split: str = "test") -> plt.Figure:
    """Compare inference latency separately for CPU and GPU methods."""
    results = efficiency.loc[efficiency["split"].eq(split)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax, device in zip(axes, ["cpu", "cuda"]):
        group = results.loc[results["device"].eq(device)].sort_values("mean_inference_time_ms")

        if group.empty:
            raise ValueError(f"{split}: missing {device} timing results.")

        colors = [MODEL_COLORS[model] for model in group["model"]]

        bars = ax.bar(
            group["model"],
            group["mean_inference_time_ms"],
            color=colors,
            width=0.6,
        )

        annotate_bars(ax, bars, decimals=3)

        device_label = "CPU" if device == "cpu" else "GPU"

        configure_axis(ax, f"{device_label} inference latency", "Mean latency (ms)")

        ax.set_ylim(0, group["mean_inference_time_ms"].max() * 1.25)

    fig.suptitle(f"Inference latency by device — {split}", fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig


def plot_quality_latency_tradeoff(efficiency: pd.DataFrame, split: str = "test") -> plt.Figure:
    """Visualize the quality-latency trade-off for neural models."""
    results = efficiency.loc[
        efficiency["split"].eq(split)
        & efficiency["device"].eq("cuda")
    ].sort_values("mean_inference_time_ms")

    if results.empty:
        raise ValueError(f"{split}: missing GPU benchmark results.")

    fig, ax = plt.subplots(figsize=(9, 6))

    for _, row in results.iterrows():
        model = row["model"]
        latency = row["mean_inference_time_ms"]
        dice = row["macro_dice"] * 100

        ax.scatter(latency, dice, s=110, color=MODEL_COLORS[model], zorder=3)

        ax.annotate(
            model,
            (latency, dice),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )

    configure_axis(ax, f"Quality-latency trade-off on GPU — {split}", "Macro Dice (%)")

    ax.set_xlabel("Mean inference latency (ms)")
    ax.margins(x=0.20, y=0.30)
    ax.grid(alpha=0.25)

    fig.tight_layout()

    return fig


def plot_precision_recall_comparison(summary: pd.DataFrame, split: str = "test") -> plt.Figure:
    """Compare Macro Precision and Macro Recall across methods."""
    results = get_ordered_results(summary, split)

    positions = np.arange(len(MODEL_ORDER))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    precision_bars = ax.bar(
        positions - width / 2,
        results["macro_precision"] * 100,
        width,
        color="#2563EB",
        label="Precision",
    )

    recall_bars = ax.bar(
        positions + width / 2,
        results["macro_recall"] * 100,
        width,
        color="#F59E0B",
        label="Recall",
    )

    annotate_bars(ax, precision_bars, decimals=1)
    annotate_bars(ax, recall_bars, decimals=1)

    configure_axis(ax, f"Precision and recall comparison — {split}", "Score (%)")

    ax.set_xticks(positions, MODEL_ORDER)
    ax.set_ylim(0, 110)
    ax.legend()

    fig.tight_layout()

    return fig


def generate_benchmark_figures(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path = "figures/benchmark",
    split: str = "test",
    dpi: int = 150,
) -> dict[str, Path]:
    """Generate and save all comparative benchmark figures.

    Args:
        tables: Validated benchmark tables.
        output_dir: Destination directory.
        split: Dataset split used for split-specific figures.
        dpi: Output image resolution.

    Returns:
        Mapping between figure names and saved image paths.
    """
    if split not in {"val", "test"}:
        raise ValueError(f"Unsupported split: {split}.")

    if not isinstance(dpi, int) or isinstance(dpi, bool) or dpi <= 0:
        raise ValueError("DPI must be a positive integer.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = tables["benchmark_summary"]
    per_image = tables["benchmark_per_image"]
    strata = tables["stratum_comparison"]
    efficiency = tables["efficiency_comparison"]

    figure_builders = {
        f"{split}_macro_dice": lambda: plot_metric_comparison(summary, "macro_dice", split),
        f"{split}_macro_iou": lambda: plot_metric_comparison(summary, "macro_iou", split),
        "validation_test_dice": lambda: plot_validation_test_comparison(summary),
        f"{split}_dice_distributions": lambda: plot_dice_distributions(per_image, split),
        f"{split}_stratum_comparison": lambda: plot_stratum_comparison(strata, split),
        f"{split}_inference_latency": lambda: plot_inference_latency(efficiency, split),
        f"{split}_quality_latency": lambda: plot_quality_latency_tradeoff(efficiency, split),
        f"{split}_precision_recall": lambda: plot_precision_recall_comparison(summary, split),
    }

    saved_paths = {}

    for name, builder in figure_builders.items():
        figure = builder()

        try:
            output_path = output_dir / f"{name}.png"

            figure.savefig(
                output_path,
                dpi=dpi,
                bbox_inches="tight",
                facecolor="white",
            )

            saved_paths[name] = output_path

        finally:
            plt.close(figure)

    return saved_paths