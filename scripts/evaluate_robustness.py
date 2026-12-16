"""Evaluate segmentation robustness against controlled image corruptions."""

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.robustness import (
    add_clean_reference,
    evaluate_robustness,
    get_corruption_conditions,
    summarize_robustness_results,
    validate_robustness_results,
)
from src.evaluation.robustness_dataset import load_robustness_samples
from src.evaluation.robustness_predictors import (
    BASELINE_CONFIGURATIONS,
    SUPPORTED_METHODS,
    create_predictor,
)


def parse_arguments() -> argparse.Namespace:
    """Parse robustness evaluation arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate segmentation robustness against image corruptions."
    )

    parser.add_argument("--models", nargs="+", choices=SUPPORTED_METHODS, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/robustness"))
    parser.add_argument("--clean-results", type=Path, default=Path("results/benchmark/benchmark_per_image.csv"))
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--warmup-iterations", type=int, default=3)

    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    """Resolve the requested inference device."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    return torch.device(device)


def load_clean_reference(
    path: str | Path,
    split: str,
    models: list[str],
    image_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load clean-image metrics for the exact evaluated image subset."""
    dataframe = pd.read_csv(path)

    required_columns = {
        "split", "model", "image_id", "dice", "iou",
        "tp", "tn", "fp", "fn",
    }

    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(f"Missing clean result columns: {missing_columns}")

    selected = dataframe[
        dataframe["split"].eq(split)
        & dataframe["model"].isin(models)
        & dataframe["image_id"].isin(image_ids)
    ].copy()

    for model_name in models:
        group = selected[selected["model"].eq(model_name)]

        if len(group) != len(image_ids):
            raise ValueError(f"{model_name}: invalid clean reference coverage.")

        if set(group["image_id"]) != image_ids:
            raise ValueError(f"{model_name}: clean reference image IDs differ.")

    summary = selected.groupby("model", as_index=False).agg(
        macro_dice=("dice", "mean"),
        macro_iou=("iou", "mean"),
    )

    return selected, summary


def validate_clean_alignment(
    corrupted_results: pd.DataFrame,
    clean_results: pd.DataFrame,
) -> None:
    """Check that clean and corrupted evaluations share reference counts."""
    clean = clean_results.copy()

    clean["clean_positive_pixels"] = clean["tp"] + clean["fn"]
    clean["clean_negative_pixels"] = clean["tn"] + clean["fp"]

    columns = [
        "model",
        "image_id",
        "clean_positive_pixels",
        "clean_negative_pixels",
    ]

    merged = corrupted_results.merge(
        clean[columns],
        on=["model", "image_id"],
        how="left",
        validate="many_to_one",
    )

    if merged[columns[2:]].isna().any().any():
        raise ValueError("Missing clean reference pixel counts.")

    if not merged["positive_pixels"].eq(merged["clean_positive_pixels"]).all():
        raise ValueError("Positive reference pixel counts differ.")

    if not merged["negative_pixels"].eq(merged["clean_negative_pixels"]).all():
        raise ValueError("Negative reference pixel counts differ.")


def verify_clean_predictions(
    samples: list[dict],
    model_name: str,
    predictor,
    clean_results: pd.DataFrame,
    sample_count: int = 3,
) -> None:
    """Verify that the predictor reproduces existing clean-image results."""
    from src.evaluation.metrics import compute_confusion_counts

    reference = clean_results[
        clean_results["model"].eq(model_name)
    ].set_index("image_id")

    for sample in samples[:sample_count]:
        prediction = predictor(sample["image"])
        counts = compute_confusion_counts(prediction, sample["mask"])
        expected = reference.loc[sample["image_id"]]

        for name, value in counts.items():
            if value != int(expected[name]):
                raise ValueError(
                    f"{model_name}: clean prediction mismatch for "
                    f"{sample['image_id']} ({name})."
                )


def save_results(
    per_image: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    split: str,
) -> None:
    """Save validated robustness evaluation tables."""
    output_dir.mkdir(parents=True, exist_ok=True)

    per_image_path = output_dir / f"{split}_per_image.csv"
    summary_path = output_dir / f"{split}_summary.csv"

    per_image.to_csv(per_image_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Per-image results: {per_image_path}")
    print(f"Summary results: {summary_path}")


def main() -> None:
    """Run robustness evaluation for selected segmentation methods."""
    args = parse_arguments()

    if len(set(args.models)) != len(args.models):
        raise ValueError("Duplicate model names are not allowed.")

    if args.warmup_iterations < 0:
        raise ValueError("Warmup iterations must be non-negative.")

    device = resolve_device(args.device)

    samples = load_robustness_samples(
        root_dir=args.root_dir,
        split=args.split,
        image_size=(256, 256),
        limit=args.limit,
    )

    image_ids = {sample["image_id"] for sample in samples}
    conditions = get_corruption_conditions()

    clean_results, clean_summary = load_clean_reference(
        path=args.clean_results,
        split=args.split,
        models=args.models,
        image_ids=image_ids,
    )

    output_dir = args.output_dir

    if args.limit is not None:
        output_dir = output_dir / "smoke_tests"

    print("Segmentation robustness evaluation")
    print("-" * 70)
    print(f"Split: {args.split}")
    print(f"Images: {len(samples)}")
    print(f"Methods: {', '.join(args.models)}")
    print(f"Corruption conditions: {len(conditions)}")
    print(f"Expected predictions: {len(samples) * len(conditions) * len(args.models)}")
    print(f"Seed: {args.seed}")
    print(f"Output directory: {output_dir}")

    all_results = []

    for model_name in args.models:
        model_device = (
            torch.device("cpu")
            if model_name in BASELINE_CONFIGURATIONS
            else device
        )

        print(f"\nEvaluating {model_name} on {model_device}")

        predictor = create_predictor(
            model_name=model_name,
            checkpoint_root=args.checkpoint_root,
            device=model_device,
            threshold=0.5,
            seed=args.seed,
        )

        verify_clean_predictions(
            samples=samples,
            model_name=model_name,
            predictor=predictor,
            clean_results=clean_results,
        )

        print("Clean prediction compatibility: PASSED")

        for _ in range(args.warmup_iterations):
            predictor(samples[0]["image"])

        if model_device.type == "cuda":
            torch.cuda.synchronize()

        results = evaluate_robustness(
            samples=samples,
            model_name=model_name,
            predictor=predictor,
            seed=args.seed,
        )

        results["split"] = args.split
        results["device"] = str(model_device)

        validate_robustness_results(
            results,
            expected_images=len(samples),
        )

        validate_clean_alignment(results, clean_results)

        summary = summarize_robustness_results(results)
        summary = add_clean_reference(summary, clean_summary)

        summary["split"] = args.split
        summary["device"] = str(model_device)

        model_directory = model_name.lower().replace("+", "plus").replace("-", "_")

        save_results(
            per_image=results,
            summary=summary,
            output_dir=output_dir / model_directory,
            split=args.split,
        )

        all_results.append(results)

        print(f"Completed predictions: {len(results)}")

        del predictor
        gc.collect()

        if model_device.type == "cuda":
            torch.cuda.empty_cache()

    combined = pd.concat(all_results, ignore_index=True)

    validate_robustness_results(
        combined,
        expected_images=len(samples),
    )

    validate_clean_alignment(combined, clean_results)

    summary = summarize_robustness_results(combined)
    summary = add_clean_reference(summary, clean_summary)

    devices = combined[["model", "device"]].drop_duplicates()

    summary = summary.merge(
        devices,
        on="model",
        validate="many_to_one",
    )

    summary["split"] = args.split

    expected_predictions = len(samples) * len(conditions) * len(args.models)

    if len(combined) != expected_predictions:
        raise ValueError("Unexpected number of robustness predictions.")

    if not np.isfinite(summary["macro_dice"]).all():
        raise ValueError("Invalid aggregated Dice scores.")

    print("\nRobustness summary")
    print("-" * 100)

    columns = [
        "model",
        "corruption",
        "severity",
        "clean_macro_dice",
        "macro_dice",
        "dice_drop_pp",
        "dice_retention_pct",
    ]

    print(summary[columns].to_string(index=False))

    save_results(
        per_image=combined,
        summary=summary,
        output_dir=output_dir,
        split=args.split,
    )

    print("\nAll robustness evaluation checks passed.")


if __name__ == "__main__":
    main()
