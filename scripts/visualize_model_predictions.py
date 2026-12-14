"""Generate qualitative visualizations of trained segmentation models."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.datasets.dataset import KvasirSegDataset
from src.datasets.transforms import SegmentationTransform
from src.evaluation.inference import load_trained_model, predict_masks, predict_probabilities
from src.evaluation.metrics import compute_segmentation_metrics
from src.utils.visualization import create_prediction_figure, save_figure


def parse_args() -> argparse.Namespace:
    """Parse command-line visualization arguments."""
    parser = argparse.ArgumentParser(description="Generate qualitative segmentation prediction figures.")

    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument("--selection", type=Path, required=True, help="Path to the qualitative selection CSV file.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=150)

    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    """Resolve the requested inference device."""
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return torch.device(device_name)


def load_selection(selection_path: str | Path) -> pd.DataFrame:
    """Load and validate the qualitative image selection.

    Args:
        selection_path: Path to the selection CSV file.

    Returns:
        Validated selection sorted by selection order.

    Raises:
        FileNotFoundError: If the selection file does not exist.
        ValueError: If the selection contains invalid or duplicate entries.
    """
    selection_path = Path(selection_path)

    if not selection_path.is_file():
        raise FileNotFoundError(f"Selection file not found: {selection_path}")

    selection = pd.read_csv(selection_path)

    required_columns = {"selection_order", "category", "image_id"}
    missing_columns = required_columns - set(selection.columns)

    if missing_columns:
        raise ValueError(f"Missing selection columns: {sorted(missing_columns)}")

    if selection.empty:
        raise ValueError("The qualitative selection is empty.")

    if selection[list(required_columns)].isna().any().any():
        raise ValueError("The selection contains missing values.")

    if selection["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs found in the selection.")

    if selection["selection_order"].duplicated().any():
        raise ValueError("Duplicate selection orders found.")

    return selection.sort_values("selection_order").reset_index(drop=True)


def tensor_to_rgb(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW image tensor into an RGB uint8 image."""
    image = image.detach().cpu().permute(1, 2, 0).numpy()
    image = np.clip(image, 0.0, 1.0)

    return np.rint(image * 255.0).astype(np.uint8)


def generate_prediction_figures(
    model: torch.nn.Module,
    dataset: KvasirSegDataset, selection: pd.DataFrame,
    output_dir: str | Path, threshold: float = 0.5,
    model_name: str = "U-Net", dpi: int = 150) -> pd.DataFrame:
    """Generate and save qualitative segmentation figures.

    Args:
        model: Trained segmentation model in evaluation mode.
        dataset: Dataset with deterministic evaluation transformations.
        selection: DataFrame containing selected image identifiers.
        output_dir: Directory used to save generated figures.
        threshold: Probability threshold for binary predictions.
        model_name: Display name of the segmentation model.
        dpi: Output figure resolution.

    Returns:
        DataFrame containing generated figure paths and segmentation metrics.

    Raises:
        ValueError: If selected images are absent from the dataset or
            visualization parameters are invalid.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if dpi <= 0:
        raise ValueError("DPI must be positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_indices = {
        str(image_id): index
        for index, image_id in enumerate(dataset.dataframe["image_id"])
    }

    missing_ids = set(selection["image_id"].astype(str)) - set(image_indices)

    if missing_ids:
        raise ValueError(f"Selected images not found in dataset: {sorted(missing_ids)}")

    records = []

    for row in selection.itertuples(index=False):
        image_id = str(row.image_id)
        category = str(row.category)
        selection_order = int(row.selection_order)

        sample = dataset[image_indices[image_id]]

        image_tensor = sample["image"]
        target_tensor = sample["mask"]

        probabilities = predict_probabilities(model, image_tensor.unsqueeze(0))
        predictions = predict_masks(probabilities, threshold=threshold)

        image = tensor_to_rgb(image_tensor)
        target = target_tensor.squeeze(0).cpu().numpy().astype(np.uint8)
        probability = probabilities[0, 0].detach().cpu().numpy()
        prediction = predictions[0, 0].detach().cpu().numpy().astype(np.uint8)

        metrics = compute_segmentation_metrics(prediction, target)

        title = (
            f"{model_name} — {category.replace('_', ' ').title()}\n"
            f"{image_id} | Dice: {metrics['dice']:.4f} | "
            f"IoU: {metrics['iou']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f}"
        )

        filename = f"{selection_order:02d}_{category}_{image_id}.png"
        output_path = output_dir / filename

        figure = create_prediction_figure(
            image=image,
            target=target,
            probability=probability,
            prediction=prediction,
            model_name=model_name,
            title=title,
        )

        try:
            save_figure(figure, output_path, dpi=dpi)
        finally:
            plt.close(figure)

        records.append({
            "selection_order": selection_order,
            "category": category,
            "image_id": image_id,
            **metrics,
            "figure_path": output_path.as_posix(),
        })

        print(f"[{selection_order:02d}/{len(selection):02d}] {category}: Dice={metrics['dice']:.4f}")

    return pd.DataFrame(records)


def main() -> None:
    """Run qualitative visualization from the command line."""
    args = parse_args()

    device = resolve_device(args.device)
    model, config = load_trained_model(args.checkpoint, device=device)

    image_size = tuple(config["data"]["image_size"])
    threshold = args.threshold if args.threshold is not None else config["training"]["threshold"]

    model_names = {
        "unet": "U-Net",
        "deeplabv3plus": "DeepLabV3+",
        "segformer": "SegFormer",
    }

    model_key = config["model"]["name"]
    model_name = model_names.get(model_key, model_key)

    transform = SegmentationTransform(image_size=image_size, training=False)
    dataset = KvasirSegDataset(split=args.split, root_dir=args.root_dir, transform=transform)

    selection = load_selection(args.selection)

    print("--- VISUALIZATION CONFIGURATION ---")
    print(f"Model: {model_name}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Split: {args.split}")
    print(f"Image size: {image_size}")
    print(f"Threshold: {threshold}")
    print(f"Selected images: {len(selection)}")
    print(f"Output directory: {args.output_dir}")
    print(f"Figure resolution: {args.dpi} DPI")

    print("\n--- FIGURE GENERATION ---")

    results = generate_prediction_figures(
        model=model,
        dataset=dataset,
        selection=selection,
        output_dir=args.output_dir,
        threshold=threshold,
        model_name=model_name,
        dpi=args.dpi,
    )

    generated_files = sum(Path(path).is_file() for path in results["figure_path"])

    print("\n--- FINAL CHECK ---")
    print(f"Selected images: {len(selection)}")
    print(f"Generated figures: {generated_files}")
    print(f"Unique image IDs: {results['image_id'].nunique()}")
    print(f"Remaining open figures: {len(plt.get_fignums())}")

    if generated_files != len(selection):
        raise RuntimeError("Some prediction figures are missing.")

    print("Qualitative visualization completed successfully.")


if __name__ == "__main__":
    main()