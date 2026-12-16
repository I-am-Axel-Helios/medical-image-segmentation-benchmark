"""Consolidate and visualize segmentation robustness results."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = ("Otsu", "K-means", "U-Net", "DeepLabV3+", "SegFormer")

CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "brightness", "contrast")

SEVERITIES = ("mild", "moderate", "severe")

MODEL_COLORS = {
    "Otsu": "#94a3b8",
    "K-means": "#64748b",
    "U-Net": "#2563eb",
    "DeepLabV3+": "#ea580c",
    "SegFormer": "#16a34a",
}

CORRUPTION_LABELS = {
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "brightness": "Reduced brightness",
    "contrast": "Reduced contrast",
}

CONDITION_KEYS = ["model", "corruption", "severity"]

PREDICTION_KEYS = CONDITION_KEYS + ["image_id"]


def load_results(root_dir):
    """Load classical and neural robustness results."""
    root_dir = Path(root_dir)

    per_image_frames = []
    summary_frames = []

    for group in ("baselines", "neural_models"):
        directory = root_dir / group

        per_image_frames.append(pd.read_csv(directory / "test_per_image.csv"))
        summary_frames.append(pd.read_csv(directory / "test_summary.csv"))

    per_image = pd.concat(per_image_frames, ignore_index=True)
    summary = pd.concat(summary_frames, ignore_index=True)

    return per_image, summary


def validate_results(per_image, summary):
    """Validate prediction coverage and aggregated robustness metrics."""
    required_columns = set(PREDICTION_KEYS + ["image_pixels", "dice", "tp", "tn", "fp", "fn"])

    missing_columns = required_columns - set(per_image.columns)

    if missing_columns:
        raise ValueError(f"Missing prediction columns: {missing_columns}")

    if len(per_image) != 9000:
        raise ValueError("Expected exactly 9000 predictions.")

    if len(summary) != 60:
        raise ValueError("Expected exactly 60 summary rows.")

    if per_image[PREDICTION_KEYS].isna().any().any():
        raise ValueError("Missing prediction identifiers.")

    if summary[CONDITION_KEYS].isna().any().any():
        raise ValueError("Missing condition identifiers.")

    if per_image.duplicated(PREDICTION_KEYS).any():
        raise ValueError("Duplicate robustness predictions.")

    if summary.duplicated(CONDITION_KEYS).any():
        raise ValueError("Duplicate robustness summary conditions.")

    if set(per_image["model"]) != set(MODELS):
        raise ValueError("Unexpected models.")

    if set(per_image["corruption"]) != set(CORRUPTIONS):
        raise ValueError("Unexpected corruption types.")

    if set(per_image["severity"]) != set(SEVERITIES):
        raise ValueError("Unexpected severity levels.")

    if not per_image["image_pixels"].eq(65536).all():
        raise ValueError("Unexpected image resolution.")

    if not per_image["dice"].between(0, 1).all():
        raise ValueError("Invalid per-image Dice scores.")

    counts = per_image.groupby(CONDITION_KEYS).size()

    if len(counts) != 60 or not counts.eq(150).all():
        raise ValueError("Incomplete corruption condition coverage.")

    confusion = per_image[["tp", "tn", "fp", "fn"]].to_numpy(dtype=float)

    if not np.isfinite(confusion).all():
        raise ValueError("Non-finite confusion counts.")

    if (confusion < 0).any() or not np.equal(confusion, np.floor(confusion)).all():
        raise ValueError("Invalid confusion counts.")

    if not np.equal(confusion.sum(axis=1), 65536).all():
        raise ValueError("Inconsistent confusion counts.")

    reference_ids = None
    reference_positive_pixels = None

    for _, group in per_image.groupby(CONDITION_KEYS):
        group = group.sort_values("image_id")

        image_ids = group["image_id"].to_numpy()
        positive_pixels = (group["tp"] + group["fn"]).to_numpy()

        if reference_ids is None:
            reference_ids = image_ids
            reference_positive_pixels = positive_pixels

        elif not np.array_equal(reference_ids, image_ids):
            raise ValueError("Inconsistent image identifiers.")

        elif not np.array_equal(reference_positive_pixels, positive_pixels):
            raise ValueError("Inconsistent reference masks.")

    recomputed = per_image.groupby(CONDITION_KEYS, as_index=False)["dice"].mean()
    recomputed = recomputed.rename(columns={"dice": "recomputed_macro_dice"})

    comparison = summary.merge(recomputed, on=CONDITION_KEYS, how="outer", validate="one_to_one", indicator=True)

    if not comparison["_merge"].eq("both").all():
        raise ValueError("Inconsistent summary conditions.")

    if not np.allclose(comparison["macro_dice"], comparison["recomputed_macro_dice"], atol=1e-8, rtol=0):
        raise ValueError("Inconsistent aggregated Dice scores.")

    if not summary["clean_macro_dice"].between(0, 1).all():
        raise ValueError("Invalid clean Dice scores.")

    if not summary.groupby("model")["clean_macro_dice"].nunique().eq(1).all():
        raise ValueError("Inconsistent clean reference scores.")

    expected_drop = 100 * (summary["clean_macro_dice"] - summary["macro_dice"])

    if not np.allclose(summary["dice_drop_pp"], expected_drop, atol=1e-6, rtol=0):
        raise ValueError("Inconsistent Dice degradation.")

    if not summary["clean_macro_dice"].gt(0).all():
        raise ValueError("Undefined Dice retention.")

    expected_retention = 100 * summary["macro_dice"] / summary["clean_macro_dice"]

    if not np.allclose(summary["dice_retention_pct"], expected_retention, atol=1e-6, rtol=0):
        raise ValueError("Inconsistent Dice retention.")


def build_model_ranking(summary):
    """Rank methods using absolute and relative robustness metrics."""
    ranking = summary.groupby("model", as_index=False).agg(
        clean_macro_dice=("clean_macro_dice", "first"),
        mean_corrupted_dice=("macro_dice", "mean"),
        worst_corrupted_dice=("macro_dice", "min"),
        mean_dice_drop_pp=("dice_drop_pp", "mean"),
        mean_retention_pct=("dice_retention_pct", "mean"),
    )

    severe = summary.loc[summary["severity"] == "severe"]

    severe_summary = severe.groupby("model", as_index=False).agg(
        severe_mean_dice=("macro_dice", "mean"),
        severe_mean_drop_pp=("dice_drop_pp", "mean"),
        severe_mean_retention_pct=("dice_retention_pct", "mean"),
    )

    ranking = ranking.merge(severe_summary, on="model", validate="one_to_one")

    ranking["rank_corrupted_dice"] = ranking["mean_corrupted_dice"].rank(ascending=False, method="min").astype(int)
    ranking["rank_retention"] = ranking["mean_retention_pct"].rank(ascending=False, method="min").astype(int)
    ranking["rank_severe_dice"] = ranking["severe_mean_dice"].rank(ascending=False, method="min").astype(int)

    return ranking.sort_values("rank_corrupted_dice").reset_index(drop=True)


def build_corruption_comparison(summary):
    """Aggregate robustness metrics by corruption type."""
    return summary.groupby(["model", "corruption"], as_index=False).agg(
        clean_macro_dice=("clean_macro_dice", "first"),
        mean_corrupted_dice=("macro_dice", "mean"),
        worst_corrupted_dice=("macro_dice", "min"),
        mean_dice_drop_pp=("dice_drop_pp", "mean"),
        mean_retention_pct=("dice_retention_pct", "mean"),
    )


def build_severity_comparison(summary):
    """Aggregate robustness metrics by severity level."""
    return summary.groupby(["model", "severity"], as_index=False).agg(
        clean_macro_dice=("clean_macro_dice", "first"),
        mean_corrupted_dice=("macro_dice", "mean"),
        mean_dice_drop_pp=("dice_drop_pp", "mean"),
        mean_retention_pct=("dice_retention_pct", "mean"),
    )


def save_figure(figure, output_path, dpi=150):
    """Save and close a benchmark figure."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")

    finally:
        plt.close(figure)


def plot_corruption_curves(summary, output_dir, dpi=150):
    """Plot Dice degradation curves for each corruption."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)

    for axis, corruption in zip(axes.flat, CORRUPTIONS):
        subset = summary.loc[summary["corruption"] == corruption]

        for model in MODELS:
            model_data = subset.loc[subset["model"] == model].set_index("severity")
            model_data = model_data.reindex(SEVERITIES)

            clean_dice = model_data["clean_macro_dice"].iloc[0]
            values = [clean_dice] + model_data["macro_dice"].tolist()

            axis.plot(range(4), values, marker="o", linewidth=2, color=MODEL_COLORS[model], label=model)

        axis.set_title(CORRUPTION_LABELS[corruption])
        axis.set_xticks(range(4), ["Clean", "Mild", "Moderate", "Severe"])
        axis.set_ylabel("Macro Dice")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    figure.legend(handles, labels, loc="lower center", ncol=5)
    figure.suptitle("Segmentation robustness under image corruptions")
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))

    save_figure(figure, Path(output_dir) / "corruption_curves.png", dpi)


def plot_robustness_heatmap(summary, output_dir, dpi=150):
    """Visualize Dice scores across all corruption conditions."""
    columns = pd.MultiIndex.from_product([CORRUPTIONS, SEVERITIES])

    matrix = summary.pivot(index="model", columns=["corruption", "severity"], values="macro_dice")
    matrix = matrix.reindex(index=MODELS, columns=columns)

    figure, axis = plt.subplots(figsize=(16, 5))

    image = axis.imshow(matrix.to_numpy(), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    labels = [f"{CORRUPTION_LABELS[c]}\n{s.title()}" for c, s in columns]

    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(MODELS)), MODELS)

    for row in range(len(MODELS)):
        for column in range(len(columns)):
            value = matrix.iloc[row, column]
            axis.text(column, row, f"{value:.3f}", ha="center", va="center", fontsize=9)

    figure.colorbar(image, ax=axis, label="Macro Dice")
    axis.set_title("Robustness benchmark across 12 corruption conditions")

    save_figure(figure, Path(output_dir) / "robustness_heatmap.png", dpi)


def plot_severe_comparison(summary, output_dir, dpi=150):
    """Compare clean and severely corrupted segmentation scores."""
    severe = summary.loc[summary["severity"] == "severe"]

    matrix = severe.pivot(index="model", columns="corruption", values="macro_dice")
    matrix = matrix.reindex(index=MODELS, columns=CORRUPTIONS)

    clean = summary.groupby("model")["clean_macro_dice"].first().reindex(MODELS)

    matrix.insert(0, "clean", clean)

    figure, axis = plt.subplots(figsize=(14, 6))

    matrix.plot(kind="bar", ax=axis, width=0.8)

    axis.set_ylabel("Macro Dice")
    axis.set_xlabel("")
    axis.set_ylim(0, 1)
    axis.set_title("Clean versus severe corruption performance")
    axis.tick_params(axis="x", rotation=0)
    axis.grid(axis="y", alpha=0.25)

    axis.legend(["Clean"] + [CORRUPTION_LABELS[c] for c in CORRUPTIONS], ncol=3)

    save_figure(figure, Path(output_dir) / "severe_corruption_comparison.png", dpi)


def plot_quality_retention(ranking, output_dir, dpi=150):
    """Compare absolute corrupted quality with relative Dice retention."""
    figure, axis = plt.subplots(figsize=(10, 6))

    for _, row in ranking.iterrows():
        model = row["model"]

        axis.scatter(row["mean_retention_pct"], row["mean_corrupted_dice"], s=100, color=MODEL_COLORS[model], label=model)

    axis.axvline(100, color="gray", linestyle="--", alpha=0.6)
    axis.set_xlabel("Mean Dice retention (%)")
    axis.set_ylabel("Mean corrupted Macro Dice")
    axis.set_ylim(0, 1)
    axis.set_title("Absolute segmentation quality versus relative robustness")
    axis.grid(alpha=0.25)
    axis.legend()

    save_figure(figure, Path(output_dir) / "quality_retention_tradeoff.png", dpi)


def plot_mean_robustness(ranking, output_dir, dpi=150):
    """Compare clean, average corrupted and severe Dice scores."""
    matrix = ranking.set_index("model").reindex(MODELS)

    columns = ["clean_macro_dice", "mean_corrupted_dice", "severe_mean_dice"]

    figure, axis = plt.subplots(figsize=(12, 6))

    matrix[columns].plot(kind="bar", ax=axis, width=0.75)

    axis.set_ylabel("Macro Dice")
    axis.set_xlabel("")
    axis.set_ylim(0, 1)
    axis.set_title("Overall segmentation robustness")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(["Clean", "All corruptions", "Severe corruptions"])
    axis.grid(axis="y", alpha=0.25)

    save_figure(figure, Path(output_dir) / "mean_robustness_comparison.png", dpi)


def plot_severity_curves(severity_comparison, output_dir, dpi=150):
    """Plot average Dice across corruption severity levels."""
    figure, axis = plt.subplots(figsize=(10, 6))

    for model in MODELS:
        subset = severity_comparison.loc[severity_comparison["model"] == model]
        subset = subset.set_index("severity").reindex(SEVERITIES)

        values = [subset["clean_macro_dice"].iloc[0]] + subset["mean_corrupted_dice"].tolist()

        axis.plot(range(4), values, marker="o", linewidth=2, color=MODEL_COLORS[model], label=model)

    axis.set_xticks(range(4), ["Clean", "Mild", "Moderate", "Severe"])
    axis.set_ylabel("Mean Macro Dice")
    axis.set_ylim(0, 1)
    axis.set_title("Average performance across corruption severity levels")
    axis.grid(alpha=0.25)
    axis.legend()

    save_figure(figure, Path(output_dir) / "severity_curves.png", dpi)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--root-dir", type=Path, default=Path("results/robustness"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/robustness/comparison"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures/robustness"))
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--skip-figures", action="store_true")

    return parser.parse_args()


def main():
    """Run the complete robustness comparison."""
    args = parse_args()

    if args.dpi <= 0:
        raise ValueError("DPI must be positive.")

    per_image, summary = load_results(args.root_dir)

    validate_results(per_image, summary)

    ranking = build_model_ranking(summary)
    corruption_comparison = build_corruption_comparison(summary)
    severity_comparison = build_severity_comparison(summary)

    tables = {
        "robustness_per_image": per_image,
        "robustness_summary": summary,
        "robustness_ranking": ranking,
        "corruption_comparison": corruption_comparison,
        "severity_comparison": severity_comparison,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Robustness benchmark consolidation")
    print("=" * 100)
    print(f"Validated predictions: {len(per_image)}")
    print(f"Validated conditions: {len(summary)}")
    print(f"Validated methods: {len(MODELS)}")
    print("\nAll integrity checks passed.")

    print("\nOverall robustness ranking")
    print("-" * 100)

    columns = [
        "model",
        "clean_macro_dice",
        "mean_corrupted_dice",
        "severe_mean_dice",
        "mean_dice_drop_pp",
        "mean_retention_pct",
        "rank_corrupted_dice",
    ]

    print(ranking[columns].to_string(index=False))

    print("\nMean Dice by corruption type")
    print("-" * 100)

    print(corruption_comparison.pivot(index="model", columns="corruption", values="mean_corrupted_dice").to_string())

    print("\nMean Dice by severity")
    print("-" * 100)

    print(severity_comparison.pivot(index="model", columns="severity", values="mean_corrupted_dice").reindex(columns=SEVERITIES).to_string())

    print("\nGenerated tables")
    print("-" * 100)

    for name, table in tables.items():
        output_path = args.output_dir / f"{name}.csv"
        table.to_csv(output_path, index=False)
        print(f"{output_path} | {len(table)} rows")

    if not args.skip_figures:
        plot_corruption_curves(summary, args.figures_dir, args.dpi)
        plot_robustness_heatmap(summary, args.figures_dir, args.dpi)
        plot_severe_comparison(summary, args.figures_dir, args.dpi)
        plot_quality_retention(ranking, args.figures_dir, args.dpi)
        plot_mean_robustness(ranking, args.figures_dir, args.dpi)
        plot_severity_curves(severity_comparison, args.figures_dir, args.dpi)

        print("\nGenerated figures: 6")

    print("\nRobustness comparison completed successfully.")


if __name__ == "__main__":
    main()