import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def select_qualitative_examples(results: pd.DataFrame, split_metadata: pd.DataFrame) -> pd.DataFrame:
    """Select diverse and distinct segmentation examples for qualitative analysis.

    Args:
        results: Per-image segmentation evaluation results.
        split_metadata: Dataset metadata containing image IDs and strata.

    Returns:
        Selected examples with their selection categories and area errors.

    Raises:
        ValueError: If required data is missing, invalid or insufficient.
    """
    required_columns = {
        "image_id",
        "dice",
        "precision",
        "recall",
        "target_positive_ratio",
        "prediction_positive_ratio",
    }

    missing_columns = required_columns - set(results.columns)

    if missing_columns:
        raise ValueError(f"Missing result columns: {sorted(missing_columns)}")

    if not {"image_id", "stratum"}.issubset(split_metadata.columns):
        raise ValueError("Split metadata must contain image_id and stratum.")

    if results["image_id"].duplicated().any():
        raise ValueError("Evaluation results contain duplicate image IDs.")

    if split_metadata["image_id"].duplicated().any():
        raise ValueError("Split metadata contains duplicate image IDs.")

    data = results.merge(
        split_metadata[["image_id", "stratum"]],
        on="image_id",
        how="left",
        validate="one_to_one",
    )

    if data["stratum"].isna().any():
        raise ValueError("Some images have no associated stratum.")

    numeric_columns = sorted(required_columns - {"image_id"})
    numeric_values = data[numeric_columns].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError("Selection metrics contain non-finite values.")

    if ((numeric_values < 0) | (numeric_values > 1)).any():
        raise ValueError("Selection metrics must be between 0 and 1.")

    if (data["target_positive_ratio"] <= 0).any():
        raise ValueError("Area error requires non-empty target masks.")

    data["area_ratio"] = data["prediction_positive_ratio"] / data["target_positive_ratio"]
    data["relative_area_error"] = data["area_ratio"] - 1.0

    median_dice = data["dice"].median()

    data["distance_to_median"] = (data["dice"] - median_dice).abs()
    data["precision_recall_gap"] = data["precision"] - data["recall"]

    selected_rows = []
    selected_ids = set()

    def add_examples(candidates: pd.DataFrame, category: str, count: int) -> None:
        """Add distinct examples from an ordered candidate table."""
        available = candidates.loc[~candidates["image_id"].isin(selected_ids)]

        if len(available) < count:
            raise ValueError(f"Insufficient distinct examples for {category}.")

        for _, row in available.head(count).iterrows():
            example = row.to_dict()
            example["category"] = category
            selected_rows.append(example)
            selected_ids.add(row["image_id"])

    add_examples(data.sort_values(["dice", "image_id"], ascending=[False, True]), "best_dice", 2)
    add_examples(data.sort_values(["dice", "image_id"]), "worst_dice", 2)
    add_examples(data.sort_values(["distance_to_median", "image_id"]), "median_dice", 2)

    undersegmented = data.loc[data["relative_area_error"] < 0]
    oversegmented = data.loc[data["relative_area_error"] > 0]

    add_examples(undersegmented.sort_values(["relative_area_error", "image_id"]), "undersegmentation", 2)
    add_examples(oversegmented.sort_values(["relative_area_error", "image_id"], ascending=[False, True]), "oversegmentation", 2)

    for stratum in range(4):
        candidates = data.loc[data["stratum"] == stratum].copy()
        stratum_median = candidates["dice"].median()
        candidates["stratum_distance"] = (candidates["dice"] - stratum_median).abs()

        add_examples(candidates.sort_values(["stratum_distance", "image_id"]), f"stratum_{stratum}", 1)

    restrictive = data.loc[data["precision_recall_gap"] > 0]
    permissive = data.loc[data["precision_recall_gap"] < 0]

    add_examples(restrictive.sort_values(["precision_recall_gap", "image_id"], ascending=[False, True]), "high_precision_low_recall", 1)
    add_examples(permissive.sort_values(["precision_recall_gap", "image_id"]), "high_recall_low_precision", 1)

    selection = pd.DataFrame(selected_rows)

    selection.insert(0, "selection_order", range(1, len(selection) + 1))

    output_columns = [
        "selection_order",
        "category",
        "image_id",
        "stratum",
        "dice",
        "precision",
        "recall",
        "target_positive_ratio",
        "prediction_positive_ratio",
        "area_ratio",
        "relative_area_error",
    ]

    return selection[output_columns]


def parse_args() -> argparse.Namespace:
    """Parse qualitative selection command-line arguments."""
    parser = argparse.ArgumentParser(description="Select qualitative segmentation examples.")

    parser.add_argument("--results", type=Path, required=True, help="Per-image evaluation CSV.")
    parser.add_argument("--split-metadata", type=Path, required=True, help="Dataset split CSV.")
    parser.add_argument("--output", type=Path, required=True, help="Output selection CSV.")

    return parser.parse_args()


def main() -> None:
    """Generate and save a qualitative segmentation selection."""
    args = parse_args()

    results = pd.read_csv(args.results)
    split_metadata = pd.read_csv(args.split_metadata)

    selection = select_qualitative_examples(results, split_metadata)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    selection.to_csv(args.output, index=False)

    print("--- QUALITATIVE SELECTION ---")
    print("Available images:", len(results))
    print("Selected images:", len(selection))
    print("Unique image IDs:", selection["image_id"].nunique())

    print("\n--- CATEGORY DISTRIBUTION ---")
    print(selection["category"].value_counts(sort=False).to_string())

    print("\n--- SELECTED EXAMPLES ---")

    columns = [
        "selection_order",
        "category",
        "image_id",
        "stratum",
        "dice",
        "precision",
        "recall",
        "relative_area_error",
    ]

    print(selection[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\n--- FINAL CHECK ---")
    print("Duplicate selections:", selection["image_id"].duplicated().sum())
    print("Output file:", args.output)
    print("File exists:", args.output.is_file())
    print("Qualitative selection completed successfully.")


if __name__ == "__main__":
    main()