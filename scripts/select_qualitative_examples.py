from pathlib import Path

import pandas as pd


RESULTS_PATH = Path("results/baselines/val_per_image.csv")
OUTPUT_PATH = Path("results/baselines/val_qualitative_selection.csv")

OTSU_CONFIGURATION = "otsu_binary"
KMEANS_CONFIGURATION = "kmeans_brighter"

EXAMPLES_PER_CATEGORY = 2

def prepare_paired_results(results: pd.DataFrame) -> pd.DataFrame:
    """Pair Otsu and K-means results for the same validation images."""
    required_columns = {"configuration", "image_id", "stratum", "positive_ratio", "dice"}

    if not required_columns.issubset(results.columns):
        raise ValueError("Missing required columns in baseline results.")

    columns = ["image_id", "stratum", "positive_ratio", "dice"]

    otsu_results = results.loc[results["configuration"] == OTSU_CONFIGURATION, columns].copy()
    kmeans_results = results.loc[results["configuration"] == KMEANS_CONFIGURATION, columns].copy()

    if otsu_results.empty or kmeans_results.empty:
        raise ValueError("Missing Otsu or K-means results.")

    otsu_results = otsu_results.rename(columns={"dice": "dice_otsu"})
    kmeans_results = kmeans_results.rename(columns={"dice": "dice_kmeans"})

    paired_results = otsu_results.merge(kmeans_results, on=["image_id", "stratum", "positive_ratio"], how="inner", validate="one_to_one")

    if len(paired_results) != len(otsu_results) or len(paired_results) != len(kmeans_results):
        raise ValueError("Incomplete pairing between baseline configurations.")

    if paired_results.isna().any().any():
        raise ValueError("Missing values in paired results.")

    paired_results["dice_difference"] = paired_results["dice_otsu"] - paired_results["dice_kmeans"]

    return paired_results


def select_qualitative_examples(paired_results: pd.DataFrame) -> pd.DataFrame:
    """Select unique examples covering performance extremes and polyp sizes."""
    selections = []
    selected_ids = set()

    selection_rules = [
        ("best_otsu", "dice_otsu", False),
        ("worst_otsu", "dice_otsu", True),
        ("otsu_wins", "dice_difference", False),
        ("kmeans_wins", "dice_difference", True),
    ]

    for selection_name, column, ascending in selection_rules:
        available = paired_results.loc[~paired_results["image_id"].isin(selected_ids)]
        selected = available.sort_values([column, "image_id"], ascending=[ascending, True]).head(EXAMPLES_PER_CATEGORY).copy()
        selected["selection"] = selection_name

        selections.append(selected)
        selected_ids.update(selected["image_id"])

    for stratum, stratum_results in paired_results.groupby("stratum", sort=True):
        median_ratio = stratum_results["positive_ratio"].median()

        available = stratum_results.loc[~stratum_results["image_id"].isin(selected_ids)].copy()
        available["distance_to_median"] = (available["positive_ratio"] - median_ratio).abs()

        selected = available.sort_values(["distance_to_median", "image_id"]).head(1).copy()
        selected = selected.drop(columns="distance_to_median")
        selected["selection"] = f"stratum_{stratum}"

        selections.append(selected)
        selected_ids.update(selected["image_id"])

    selection = pd.concat(selections, ignore_index=True)

    expected_count = len(selection_rules) * EXAMPLES_PER_CATEGORY + paired_results["stratum"].nunique()

    if len(selection) != expected_count:
        raise ValueError("Incomplete qualitative selection.")

    if selection["image_id"].duplicated().any():
        raise ValueError("Duplicate images in qualitative selection.")

    return selection


def main() -> None:
    """Generate and save the qualitative validation selection."""
    results = pd.read_csv(RESULTS_PATH)

    paired_results = prepare_paired_results(results)
    selection = select_qualitative_examples(paired_results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    selection.to_csv(OUTPUT_PATH, index=False)

    print(f"Number of paired images: {len(paired_results)}")
    print(f"Number of selections: {len(selection)}")
    print(f"Number of unique images: {selection['image_id'].nunique()}")

    print("\nSelected images:")
    print(selection.to_string(index=False))

    print(f"\nSelection saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()