import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.union_find import UnionFind

IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "Kvasir-SEG" / "images"
ANNOTATIONS_PATH = PROJECT_ROOT / "results" / "perceptual_duplicates_reviewed.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "image_groups.csv"

def collect_image_paths(images_dir: Path) -> list[str]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")

    image_paths = sorted(images_dir.glob("*.jpg"))

    if not image_paths:
        raise ValueError(f"No JPG images found in: {images_dir}")

    relative_paths = [path.relative_to(PROJECT_ROOT).as_posix() for path in image_paths if path.is_file()]

    return relative_paths

def load_annotations(annotations_path: Path, image_paths: list[str]) -> pd.DataFrame:
    if not annotations_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {annotations_path}")

    annotations = pd.read_csv(annotations_path)

    required_columns = {"pair_id", "image_a", "image_b", "review_status"}

    missing_columns = required_columns - set(annotations.columns)

    if missing_columns:
        raise ValueError(f"Missing annotation columns: {missing_columns}")

    if annotations.empty:
        raise ValueError("The annotation file is empty.")

    if annotations[list(required_columns)].isna().any().any():
        raise ValueError("Missing values detected in required annotation columns.")

    if annotations["pair_id"].duplicated().any():
        raise ValueError("Duplicate pair IDs detected.")

    valid_statuses = {"related", "unrelated"}

    invalid_statuses = set(annotations["review_status"]) - valid_statuses

    if invalid_statuses:
        raise ValueError(f"Invalid or unresolved review statuses: {invalid_statuses}")

    known_images = set(image_paths)

    referenced_images = set(annotations["image_a"]) | set(annotations["image_b"])

    unknown_images = referenced_images - known_images

    if unknown_images:
        raise ValueError(f"Unknown images referenced in annotations: {unknown_images}")

    if (annotations["image_a"] == annotations["image_b"]).any():
        raise ValueError("Self-referencing image pairs detected.")

    return annotations

if __name__ == "__main__":
    image_paths = collect_image_paths(IMAGES_DIR)
    annotations = load_annotations(ANNOTATIONS_PATH, image_paths)

    union_find = UnionFind(image_paths)
    initial_groups = union_find.get_groups()

    print(f"Number of images: {len(image_paths)}")
    print(f"Number of reviewed pairs: {len(annotations)}")
    print(f"Number of initial groups: {len(initial_groups)}")
    print(f"Number of singleton groups: {sum(len(members) == 1 for members in initial_groups.values())}")
    print(f"Largest group size: {max(len(members) for members in initial_groups.values())}")

    print("\nFirst 3 initial groups:")

    for representative, members in list(initial_groups.items())[:3]:
        print(f"Representative: {representative}")
        print(f"Members: {members}")

    related_pairs = annotations[annotations["review_status"] == "related"]

    for row in related_pairs.itertuples(index=False):
        union_find.union(row.image_a, row.image_b)

    final_groups = union_find.get_groups()

    print("\nNumber of related pairs:", len(related_pairs))
    print("Number of final groups:", len(final_groups))
    print("Number of singleton groups:", sum(len(members) == 1 for members in final_groups.values()))
    print("Number of non-singleton groups:", sum(len(members) > 1 for members in final_groups.values()))
    print("Largest group size:", max(len(members) for members in final_groups.values()))
    print("Total number of grouped images:", sum(len(members) for members in final_groups.values()))

    grouped_images = [image for members in final_groups.values() for image in members]

    assert len(grouped_images) == len(image_paths), "Incorrect number of grouped images."
    assert len(grouped_images) == len(set(grouped_images)), "Duplicate group membership detected."
    assert set(grouped_images) == set(image_paths), "Missing or unexpected images detected."
    assert all(len(members) > 0 for members in final_groups.values()), "Empty group detected."
    assert all(root in members for root, members in final_groups.items()), "Invalid group representative."

    print("\nGROUP INTEGRITY CHECKS")
    print("Image count: PASSED")
    print("Unique membership: PASSED")
    print("Dataset coverage: PASSED")
    print("Non-empty groups: PASSED")
    print("Group representatives: PASSED")

    related_violations = []
    unrelated_violations = []

    for row in annotations.itertuples(index=False):
        same_group = union_find.find(row.image_a) == union_find.find(row.image_b)

        if row.review_status == "related" and not same_group:
            related_violations.append(row.pair_id)

        elif row.review_status == "unrelated" and same_group:
            unrelated_violations.append(row.pair_id)

    print("\nRELATIONAL INTEGRITY CHECKS")
    print("Related pairs checked:", len(related_pairs))
    print("Unrelated pairs checked:", sum(annotations["review_status"] == "unrelated"))
    print("Related violations:", len(related_violations))
    print("Unrelated violations:", len(unrelated_violations))

    assert not related_violations, f"Related pairs in different groups: {related_violations}"
    assert not unrelated_violations, f"Unrelated pairs in the same group: {unrelated_violations}"

    print("Relational integrity: PASSED")

    sorted_groups = [sorted(members) for members in final_groups.values()]
    sorted_groups.sort(key=lambda members: members[0])

    identified_groups = {}

    for group_index, members in enumerate(sorted_groups, start=1):
        group_id = f"group_{group_index:04d}"
        identified_groups[group_id] = members

    print("\nGROUP IDENTIFICATION SUMMARY")
    print("Number of identified groups:", len(identified_groups))
    print("Number of unique group IDs:", len(set(identified_groups.keys())))

    print("\nFirst 3 identified groups:")

    for group_id, members in list(identified_groups.items())[:3]:
        print("Group ID:", group_id)
        print("Members:", members)

    print("\nLast group ID:", list(identified_groups.keys())[-1])

    group_records = []

    for group_id, members in identified_groups.items():
        group_size = len(members)

        for image_path in members:
            group_records.append({
                "image_path": image_path,
                "group_id": group_id,
                "group_size": group_size,
                "is_singleton": group_size == 1
            })

    groups_df = pd.DataFrame(group_records)

    groups_df = groups_df.sort_values("image_path").reset_index(drop=True)

    print("\nIMAGE GROUPS DATAFRAME SUMMARY")
    print("DataFrame shape:", groups_df.shape)
    print("Number of unique image paths:", groups_df["image_path"].nunique())
    print("Number of unique group IDs:", groups_df["group_id"].nunique())

    print("\nFirst 5 rows:")
    print(groups_df.head().to_string(index=False))

    print("\nGroup size distribution (image-level):")
    print(groups_df["group_size"].value_counts().sort_index())

    print("\nSingleton distribution (image-level):")
    print(groups_df["is_singleton"].value_counts())

    output_path = Path("results/image_groups.csv")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    groups_df.to_csv(output_path, index=False, encoding="utf-8")

    print("\nIMAGE GROUPS EXPORT SUMMARY")
    print("Output file:", output_path.resolve())
    print("File exists:", output_path.is_file())
    print("Number of exported rows:", len(groups_df))
    print("File size (bytes):", output_path.stat().st_size)

    reloaded_groups_df = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(groups_df, reloaded_groups_df)

    print("\nCSV ROUND-TRIP VALIDATION")
    print("Reloaded DataFrame shape:", reloaded_groups_df.shape)
    print("Original and reloaded DataFrames: IDENTICAL")

    print("\nReloaded column data types:")
    print(reloaded_groups_df.dtypes)

    print("\nCSV round-trip validation: PASSED")