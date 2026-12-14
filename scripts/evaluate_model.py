"""Evaluate a trained medical image segmentation model."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from src.datasets.dataset import KvasirSegDataset
from src.datasets.transforms import SegmentationTransform
from src.evaluation.inference import evaluate_model, load_trained_model


def parse_args() -> argparse.Namespace:
    """Parse command-line evaluation arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a trained medical image segmentation model.")

    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val", help="Dataset split to evaluate.")
    parser.add_argument("--root-dir", type=Path, default=Path("."), help="Dataset and split root directory.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu", help="Inference device.")
    parser.add_argument("--threshold", type=float, default=None, help="Override the configured probability threshold.")
    parser.add_argument("--warmup-iterations", type=int, default=3, help="Number of untimed warmup predictions.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for evaluation results.")

    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    """Resolve the requested inference device."""
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    return torch.device(device_name)


def main() -> None:
    """Load, evaluate and export a trained segmentation model."""
    args = parse_args()
    device = resolve_device(args.device)

    model, config = load_trained_model(args.checkpoint, device=device)

    experiment_name = config["experiment"]["name"]
    model_name = config["model"]["name"]
    image_size = tuple(config["data"]["image_size"])

    threshold = args.threshold

    if threshold is None:
        threshold = config["training"]["threshold"]

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if args.warmup_iterations < 0:
        raise ValueError("Warmup iterations must be non-negative.")

    output_dir = args.output_dir

    if output_dir is None:
        output_dir = args.root_dir / "results" / experiment_name / "evaluation"

    transform = SegmentationTransform(image_size=image_size, training=False)
    dataset = KvasirSegDataset(split=args.split, root_dir=args.root_dir, transform=transform)

    print("--- EVALUATION CONFIGURATION ---")
    print("Experiment:", experiment_name)
    print("Model:", model_name)
    print("Checkpoint:", args.checkpoint)
    print("Device:", device)
    print("Split:", args.split)
    print("Images:", len(dataset))
    print("Image size:", image_size)
    print("Threshold:", threshold)
    print("Warmup iterations:", args.warmup_iterations)
    print("Output directory:", output_dir)

    print("\n--- EVALUATION ---", flush=True)

    results, summary = evaluate_model(
        model=model,
        dataset=dataset,
        threshold=threshold,
        warmup_iterations=args.warmup_iterations,
    )

    metadata = {
        "experiment": experiment_name,
        "model": model_name,
        "split": args.split,
        "checkpoint": args.checkpoint.as_posix(),
        "device": str(device),
        "image_height": image_size[0],
        "image_width": image_size[1],
        "threshold": threshold,
        "warmup_iterations": args.warmup_iterations,
        "batch_size": 1,
    }

    summary_dataframe = pd.DataFrame([{**metadata, **summary}])

    output_dir.mkdir(parents=True, exist_ok=True)

    per_image_path = output_dir / f"{args.split}_per_image.csv"
    summary_path = output_dir / f"{args.split}_summary.csv"

    results.to_csv(per_image_path, index=False)
    summary_dataframe.to_csv(summary_path, index=False)

    print("\n--- EVALUATION SUMMARY ---")
    print("Images evaluated:", summary["num_images"])

    for name in [
        "macro_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "macro_balanced_accuracy",
        "macro_dice",
        "micro_dice",
        "macro_iou",
        "micro_iou",
        "std_dice",
        "mean_inference_time_ms",
        "median_inference_time_ms",
    ]:
        print(f"{name}: {summary[name]:.6f}")

    print("\n--- SAVED RESULTS ---")
    print("Per-image results:", per_image_path)
    print("Aggregated results:", summary_path)
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()