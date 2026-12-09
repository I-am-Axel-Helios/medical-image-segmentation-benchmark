import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

CANDIDATES_PATH = RESULTS_DIR / "perceptual_duplicates.csv"
REVIEWED_PATH = RESULTS_DIR / "perceptual_duplicates_reviewed.csv"

VALID_STATUSES = {"related", "unrelated", "uncertain"}
PAIR_KEYS = ["image_a", "image_b"]


def save_annotations(start, end, related, uncertain):
    candidates = pd.read_csv(CANDIDATES_PATH)

    if not 1 <= start <= end <= len(candidates):
        raise ValueError("Invalid pair range.")

    pair_ids = set(range(start, end+1))

    if not (related | uncertain).issubset(pair_ids):
        raise ValueError("Annotation outside the selected range.")

    if related & uncertain:
        raise ValueError("Conflicting annotations.")

    if candidates.duplicated(subset=PAIR_KEYS).any():
        raise ValueError("Duplicate candidate pairs detected.")

    batch = candidates.iloc[start - 1:end].copy()
    batch.insert(0, "pair_id", range(start, end + 1))
    batch["review_status"] = "unrelated"
    batch.loc[batch["pair_id"].isin(related), "review_status"] = "related"
    batch.loc[batch["pair_id"].isin(uncertain), "review_status"] = "uncertain"

    if REVIEWED_PATH.exists():
        previous = pd.read_csv(REVIEWED_PATH)
        reviewed = pd.concat([previous, batch], ignore_index=True)
        reviewed = reviewed.drop_duplicates(subset=PAIR_KEYS, keep="last")
    else:
        reviewed = batch.copy()

    if not reviewed["review_status"].isin(VALID_STATUSES).all():
        raise ValueError("Invalid review status detected.")

    reviewed = reviewed.sort_values("pair_id").reset_index(drop=True)
    temporary_path = REVIEWED_PATH.with_suffix(".tmp")
    reviewed.to_csv(temporary_path, index=False)
    temporary_path.replace(REVIEWED_PATH)

    print("\n" + "=" * 60)
    print("PERCEPTUAL DUPLICATE REVIEW SUMMARY")
    print("=" * 60)

    print(f"Batch saved: pairs {start} to {end}")
    print(f"Reviewed pairs: {len(reviewed)}/{len(candidates)}")
    print(f"Review progress: {100 * len(reviewed) / len(candidates):.2f}%")

    print("\nReview status distribution:")

    print(reviewed["review_status"].value_counts().to_string())

    print(f"\nAnnotations saved: {REVIEWED_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Save validated perceptual duplicate annotations.")

    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--related", type=int, nargs="*", default=[])
    parser.add_argument("--uncertain", type=int, nargs="*", default=[])

    args = parser.parse_args()

    save_annotations(args.start, args.end, set(args.related), set(args.uncertain))


if __name__ == "__main__":
    main()