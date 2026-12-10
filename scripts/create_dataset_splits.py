from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STATISTICS_PATH = PROJECT_ROOT / "results" / "dataset_statistics.csv"
GROUPS_PATH = PROJECT_ROOT / "results" / "image_groups.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

RANDOM_SEED = 42
N_STRATA = 4

SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

statistics_df = pd.read_csv(STATISTICS_PATH)
groups_df = pd.read_csv(GROUPS_PATH)

print("DATASET SPLITTING CONFIGURATION")
print(f"Random seed: {RANDOM_SEED}")
print(f"Number of strata: {N_STRATA}")
print(f"Split ratios: {SPLIT_RATIOS}")

print("\nDATAFRAME LOADING SUMMARY")
print(f"Statistics shape: {statistics_df.shape}")
print(f"Groups shape: {groups_df.shape}")

print("\nStatistics columns:")
print(statistics_df.columns.tolist())

print("\nGroups columns:")
print(groups_df.columns.tolist())

# Merge dataset statistics with perceptual image groups
groups_df["image_filename"] = groups_df["image_path"].apply(lambda path: Path(path).name)

if statistics_df["image_filename"].duplicated().any():
    raise ValueError("Duplicate image filenames in dataset statistics.")

if groups_df["image_filename"].duplicated().any():
    raise ValueError("Duplicate image filenames in image groups.")

dataset_df = statistics_df.merge(groups_df, on="image_filename", how="outer", validate="one_to_one", indicator=True)

if not dataset_df["_merge"].eq("both").all():
    raise ValueError("Unmatched images detected during the merge.")

dataset_df = dataset_df.drop(columns="_merge")

if len(dataset_df) != len(statistics_df) or len(dataset_df) != len(groups_df):
    raise ValueError("Image count mismatch after merging.")

if not dataset_df["positive_ratio"].between(0, 1).all():
    raise ValueError("Invalid or missing positive pixel ratios.")

print("\nMERGED DATAFRAME SUMMARY")
print(f"DataFrame shape: {dataset_df.shape}")
print(f"Number of unique images: {dataset_df['image_filename'].nunique()}")
print(f"Number of unique groups: {dataset_df['group_id'].nunique()}")
print("Merge integrity: PASSED")


# Compute quantile-based strata
dataset_df["stratum"], bin_edges = pd.qcut(dataset_df["positive_ratio"], q=N_STRATA, labels=False, retbins=True)

dataset_df["stratum"] = dataset_df["stratum"].astype(int)

print("\nSTRATIFICATION SUMMARY")
print(f"Number of strata: {dataset_df['stratum'].nunique()}")
print(f"Quantile boundaries: {bin_edges}")

print("\nStratum distribution:")
print(dataset_df["stratum"].value_counts().sort_index())

print("\nStratum statistics:")
print(dataset_df.groupby("stratum")["positive_ratio"].agg(["count", "min", "max", "mean", "median"]))

print("\nFirst 5 stratified images:")
print(dataset_df[["image_filename", "group_id", "positive_ratio", "stratum"]].head().to_string(index=False))

# Compute target image counts for each stratum and split
split_names = list(SPLIT_RATIOS.keys())
stratum_counts = dataset_df["stratum"].value_counts().sort_index()

if N_STRATA != 4 or not stratum_counts.eq(250).all():
    raise ValueError("Unexpected stratum distribution for the current splitting protocol.")

target_counts = pd.DataFrame(
    [
        [175, 38, 37],
        [175, 37, 38],
        [175, 38, 37],
        [175, 37, 38],
    ],
    index=stratum_counts.index,
    columns=split_names,
)

target_counts.index.name = "stratum"

remaining_counts = target_counts.copy()

print("\nTARGET SPLIT COUNTS")
print(target_counts)

print("\nTarget split totals:")
print(target_counts.sum(axis=0))


# Initialize reproducible random generator
rng = np.random.default_rng(RANDOM_SEED)

group_assignments = {}

group_vectors = pd.crosstab(dataset_df["group_id"], dataset_df["stratum"])
group_vectors = group_vectors.reindex(columns=stratum_counts.index, fill_value=0)

group_sizes = group_vectors.sum(axis=1)

non_singleton_ids = group_sizes[group_sizes > 1].index.tolist()
singleton_ids = group_sizes[group_sizes == 1].index.tolist()

rng.shuffle(non_singleton_ids)

print("\nGROUP ALLOCATION SUMMARY")
print(f"Non-singleton groups: {len(non_singleton_ids)}")
print(f"Singleton groups: {len(singleton_ids)}")


# Allocate non-singleton groups first
for group_id in non_singleton_ids:
    group_vector = group_vectors.loc[group_id]

    eligible_splits = []

    for split_name in split_names:
        if remaining_counts[split_name].ge(group_vector).all():
            eligible_splits.append(split_name)

    if not eligible_splits:
        raise ValueError(f"No eligible split for group {group_id}.")

    weights = np.array([remaining_counts[split_name].sum() for split_name in eligible_splits], dtype=float)
    probabilities = weights / weights.sum()

    selected_split = rng.choice(eligible_splits, p=probabilities)
    group_assignments[group_id] = selected_split
    remaining_counts[selected_split] -= group_vector

    print(f"{group_id} -> {selected_split} | Stratum vector: {group_vector.tolist()}")


print("\nREMAINING COUNTS AFTER NON-SINGLETON ALLOCATION")
print(remaining_counts)


# Allocate singleton groups according to remaining quotas
for stratum in stratum_counts.index:
    stratum_singletons = [group_id for group_id in singleton_ids if group_vectors.loc[group_id, stratum] == 1]
    rng.shuffle(stratum_singletons)
    required_count = int(remaining_counts.loc[stratum].sum())

    if len(stratum_singletons) != required_count:
        raise ValueError(f"Singleton count mismatch for stratum {stratum}.")

    offset = 0

    for split_name in split_names:
        count = int(remaining_counts.loc[stratum, split_name])
        selected_groups = stratum_singletons[offset:offset + count]

        for group_id in selected_groups:
            group_assignments[group_id] = split_name

        offset += count
        remaining_counts.loc[stratum, split_name] -= count

# Assign each image to its group's split
dataset_df["split"] = dataset_df["group_id"].map(group_assignments)

if dataset_df["split"].isna().any():
    raise ValueError("Unassigned images detected.")

if not remaining_counts.eq(0).all().all():
    raise ValueError("Some target quotas were not satisfied.")

print("\nFINAL ALLOCATION SUMMARY")
print(f"Number of assigned groups: {len(group_assignments)}")
print(f"Number of assigned images: {dataset_df['split'].notna().sum()}")

print("\nRemaining quotas:")
print(remaining_counts)

print("\nFinal split distribution:")
print(dataset_df["split"].value_counts().reindex(split_names))

print("\nFinal stratum distribution:")
print(pd.crosstab(dataset_df["stratum"], dataset_df["split"]).reindex(columns=split_names))

# Validate final dataset splits
split_dataframes = {split_name: dataset_df[dataset_df["split"] == split_name].copy() for split_name in split_names}

image_sets = {split_name: set(split_df["image_filename"]) for split_name, split_df in split_dataframes.items()}
group_sets = {split_name: set(split_df["group_id"]) for split_name, split_df in split_dataframes.items()}

expected_split_sizes = target_counts.sum(axis=0).to_dict()
actual_split_sizes = dataset_df["split"].value_counts().to_dict()

actual_stratum_counts = pd.crosstab(dataset_df["stratum"], dataset_df["split"]).reindex(index=target_counts.index, columns=split_names, fill_value=0)

split_pairs = [("train", "val"), ("train", "test"), ("val", "test")]

image_overlaps = {f"{a}-{b}": len(image_sets[a] & image_sets[b]) for a, b in split_pairs}
group_overlaps = {f"{a}-{b}": len(group_sets[a] & group_sets[b]) for a, b in split_pairs}

fragmented_groups = dataset_df.groupby("group_id")["split"].nunique().gt(1).sum()

checks = {
    "Image count": len(dataset_df) == 1000,
    "Unique image membership": dataset_df["image_filename"].is_unique,
    "Valid split labels": dataset_df["split"].isin(split_names).all(),
    "Dataset coverage": set.union(*image_sets.values()) == set(statistics_df["image_filename"]),
    "Group coverage": set.union(*group_sets.values()) == set(groups_df["group_id"]),
    "Image disjointness": all(count == 0 for count in image_overlaps.values()),
    "Group disjointness": all(count == 0 for count in group_overlaps.values()),
    "Group integrity": fragmented_groups == 0,
    "Split sizes": actual_split_sizes == expected_split_sizes,
    "Stratum quotas": actual_stratum_counts.equals(target_counts),
}

print("\nFINAL SPLIT INTEGRITY CHECKS")

for check_name, passed in checks.items():
    print(f"{check_name}: {'PASSED' if passed else 'FAILED'}")

if not all(checks.values()):
    raise ValueError("Dataset split integrity validation failed.")

print("\nImage overlaps:")
print(image_overlaps)

print("\nGroup overlaps:")
print(group_overlaps)

print(f"\nFragmented groups: {fragmented_groups}")


# Compare positive pixel ratio statistics
print("\nPOSITIVE PIXEL RATIO STATISTICS BY SPLIT")
ratio_statistics = dataset_df.groupby("split")["positive_ratio"].agg(["count", "min", "max", "mean", "median", "std"]).reindex(split_names)
print(ratio_statistics.round(6))

print("\nSTRATUM PROPORTIONS BY SPLIT (%)")
stratum_proportions = actual_stratum_counts.div(actual_stratum_counts.sum(axis=0), axis=1) * 100
print(stratum_proportions.round(2))


# Prepare portable image and mask paths
dataset_df["mask_path"] = dataset_df["mask_filename"].apply(lambda filename: (Path("data") / "raw" / "Kvasir-SEG" / "masks" / filename).as_posix())

missing_images = [path for path in dataset_df["image_path"] if not (PROJECT_ROOT / path).is_file()]
missing_masks = [path for path in dataset_df["mask_path"] if not (PROJECT_ROOT / path).is_file()]

print("\nFILE EXISTENCE CHECKS")
print(f"Missing images: {len(missing_images)}")
print(f"Missing masks: {len(missing_masks)}")

if missing_images or missing_masks:
    raise FileNotFoundError("Missing image or mask files detected.")


# Export dataset splits
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

export_columns = [
    "image_id",
    "image_filename",
    "mask_filename",
    "image_path",
    "mask_path",
    "group_id",
    "group_size",
    "is_singleton",
    "positive_ratio",
    "stratum",
    "split",
]

print("\nDATASET SPLIT EXPORT SUMMARY")

for split_name in split_names:
    split_df = dataset_df.loc[dataset_df["split"] == split_name, export_columns].sort_values("image_filename").reset_index(drop=True)

    output_path = SPLITS_DIR / f"{split_name}.csv"

    split_df.to_csv(output_path, index=False)
    reloaded_df = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(split_df, reloaded_df, check_exact=False, rtol=1e-12, atol=1e-15)

    print(f"{split_name}.csv: {len(reloaded_df)} images | {output_path.stat().st_size} bytes | Round-trip: PASSED")

print("\nAll dataset splits successfully validated and exported.")