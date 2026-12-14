"""Command-line entry point for medical image segmentation training."""

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.datasets.dataloaders import create_dataloaders
from src.models.unet import UNet
from src.training.callbacks import load_checkpoint
from src.training.losses import BCEDiceLoss
from src.training.trainer import fit


def parse_args() -> argparse.Namespace:
    """Parse command-line training arguments."""
    parser = argparse.ArgumentParser(description="Train a medical image segmentation model.")

    parser.add_argument("--config", type=Path, required=True, help="Path to the YAML configuration.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint used to resume training.")
    parser.add_argument("--root-dir", type=Path, default=Path("."), help="Dataset and split root directory.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None, help="Override the configured device.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the maximum total epochs.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override the number of DataLoader workers.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Override the checkpoint directory.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Override the results directory.")

    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    """Load a YAML experiment configuration."""
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a dictionary")

    required_sections = {"experiment", "data", "model", "loss", "optimizer", "training", "output"}
    missing_sections = required_sections - config.keys()

    if missing_sections:
        raise ValueError(f"Missing configuration sections: {sorted(missing_sections)}")

    return config


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    """Resolve the requested computation device."""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device_name not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device_name}")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    return torch.device(device_name)


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply command-line overrides without modifying the original config."""
    config = copy.deepcopy(config)

    if args.device is not None:
        config["training"]["device"] = args.device

    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    if args.num_workers is not None:
        config["data"]["num_workers"] = args.num_workers

    if args.checkpoint_dir is not None:
        config["output"]["checkpoint_dir"] = str(args.checkpoint_dir)

    if args.results_dir is not None:
        config["output"]["results_dir"] = str(args.results_dir)

    return config


def validate_resume_config(saved_config: dict, current_config: dict) -> None:
    """Reject incompatible experiment configurations during resume."""
    for section in ["experiment", "data", "model", "loss", "optimizer"]:
        if saved_config[section] != current_config[section]:
            raise ValueError(f"Incompatible resume configuration: {section}")

    allowed_changes = {"epochs", "device"}

    saved_training = {key: value for key, value in saved_config["training"].items() if key not in allowed_changes}
    current_training = {key: value for key, value in current_config["training"].items() if key not in allowed_changes}

    if saved_training != current_training:
        raise ValueError("Incompatible resume configuration: training")


def main() -> None:
    """Build and execute the configured segmentation experiment."""
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)

    experiment_config = config["experiment"]
    data_config = config["data"]
    model_config = config["model"]
    loss_config = config["loss"]
    optimizer_config = config["optimizer"]
    training_config = config["training"]
    output_config = config["output"]

    device = resolve_device(training_config["device"])
    seed = experiment_config["seed"]

    set_seed(seed)

    checkpoint_dir = Path(output_config["checkpoint_dir"])
    results_dir = Path(output_config["results_dir"])

    if args.resume is not None:
        checkpoint = load_checkpoint(args.resume)
        validate_resume_config(checkpoint["config"], config)

        if args.resume.resolve() != (checkpoint_dir / "last.pt").resolve():
            raise ValueError("Resume from last.pt in the configured checkpoint directory")

        if not (checkpoint_dir / "best.pt").is_file():
            raise FileNotFoundError("The best checkpoint is missing")

        del checkpoint

    elif any((checkpoint_dir / name).exists() for name in ["last.pt", "best.pt"]):
        raise FileExistsError("Checkpoints already exist. Resume training or choose a new output directory.")

    if model_config["name"] != "unet":
        raise ValueError(f"Unsupported model: {model_config['name']}")

    if loss_config["name"] != "bce_dice":
        raise ValueError(f"Unsupported loss: {loss_config['name']}")

    if optimizer_config["name"] != "adamw":
        raise ValueError(f"Unsupported optimizer: {optimizer_config['name']}")

    dataloaders = create_dataloaders(
        root_dir=args.root_dir,
        image_size=tuple(data_config["image_size"]),
        batch_size=data_config["batch_size"],
        num_workers=data_config["num_workers"],
        pin_memory=device.type == "cuda",
        augment_train=data_config["augment_train"],
        seed=seed,
    )

    model = UNet(
        in_channels=model_config["in_channels"],
        out_channels=model_config["out_channels"],
        base_channels=model_config["base_channels"],
    ).to(device)

    criterion = BCEDiceLoss(
        alpha=loss_config["alpha"],
        epsilon=loss_config["epsilon"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
    )

    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    use_amp = training_config["amp"] and device.type == "cuda"

    print("--- EXPERIMENT CONFIGURATION ---")
    print("Experiment:", experiment_config["name"])
    print("Device:", device)
    print("Seed:", seed)
    print("Model:", model_config["name"])
    print("Parameters:", f"{num_parameters:,}")
    print("Image size:", data_config["image_size"])
    print("Batch size:", data_config["batch_size"])
    print("Train samples:", len(dataloaders["train"].dataset))
    print("Validation samples:", len(dataloaders["val"].dataset))
    print("Maximum epochs:", training_config["epochs"])
    print("Mixed precision:", use_amp)
    print("Checkpoint directory:", checkpoint_dir)
    print("Results directory:", results_dir)

    results_dir.mkdir(parents=True, exist_ok=True)

    with (results_dir / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    print("\n--- TRAINING ---")

    history = fit(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=training_config["epochs"],
        checkpoint_dir=checkpoint_dir,
        config=config,
        amp=use_amp,
        threshold=training_config["threshold"],
        patience=training_config["early_stopping_patience"],
        min_delta=training_config["min_delta"],
        monitor=training_config["monitor"],
        resume_from=args.resume,
    )

    history_df = pd.DataFrame(history)
    history_path = results_dir / "history.csv"
    history_df.to_csv(history_path, index=False)

    print("\n--- TRAINING SUMMARY ---")
    print("Completed epochs:", len(history))
    print("History saved:", history_path)

    if history:
        print("Best validation score:", history[-1]["best_score"])
        print("Best checkpoint:", checkpoint_dir / "best.pt")
        print("Last checkpoint:", checkpoint_dir / "last.pt")


if __name__ == "__main__":
    main()