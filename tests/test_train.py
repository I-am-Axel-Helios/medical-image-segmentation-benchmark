"""Unit tests for the segmentation training command-line interface."""

import argparse
import copy
import io
import random
import tempfile
import unittest

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import train
from src.training.callbacks import capture_rng_state, restore_rng_state


def create_test_config(root: Path) -> dict:
    """Create a minimal valid training configuration."""
    return {
        "experiment": {
            "name": "unit_test",
            "seed": 42,
        },
        "data": {
            "image_size": [32, 32],
            "batch_size": 2,
            "num_workers": 0,
            "augment_train": False,
        },
        "model": {
            "name": "unet",
            "in_channels": 3,
            "out_channels": 1,
            "base_channels": 8,
        },
        "loss": {
            "name": "bce_dice",
            "alpha": 0.5,
            "epsilon": 1e-6,
        },
        "optimizer": {
            "name": "adamw",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
        },
        "training": {
            "epochs": 2,
            "device": "cpu",
            "amp": True,
            "threshold": 0.5,
            "early_stopping_patience": 7,
            "min_delta": 0.0,
            "monitor": "macro_dice",
        },
        "output": {
            "checkpoint_dir": str(root / "checkpoints"),
            "results_dir": str(root / "results"),
        },
    }


class TestParseArgs(unittest.TestCase):
    """Test command-line argument parsing."""

    def parse(self, arguments: list[str]) -> argparse.Namespace:
        """Parse synthetic command-line arguments."""
        with patch("sys.argv", ["train.py", *arguments]):
            return train.parse_args()

    def test_required_config(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                self.parse([])

        self.assertEqual(context.exception.code, 2)

    def test_default_arguments(self):
        args = self.parse(["--config", "configs/unet.yaml"])

        self.assertEqual(args.config, Path("configs/unet.yaml"))
        self.assertEqual(args.root_dir, Path("."))
        self.assertIsNone(args.resume)
        self.assertIsNone(args.device)
        self.assertIsNone(args.epochs)
        self.assertIsNone(args.num_workers)
        self.assertIsNone(args.checkpoint_dir)
        self.assertIsNone(args.results_dir)

    def test_all_arguments(self):
        args = self.parse([
            "--config", "configs/unet.yaml",
            "--resume", "checkpoints/last.pt",
            "--root-dir", "dataset",
            "--device", "cuda",
            "--epochs", "30",
            "--num-workers", "2",
            "--checkpoint-dir", "checkpoints",
            "--results-dir", "results",
        ])

        self.assertEqual(args.config, Path("configs/unet.yaml"))
        self.assertEqual(args.resume, Path("checkpoints/last.pt"))
        self.assertEqual(args.root_dir, Path("dataset"))
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.epochs, 30)
        self.assertEqual(args.num_workers, 2)
        self.assertEqual(args.checkpoint_dir, Path("checkpoints"))
        self.assertEqual(args.results_dir, Path("results"))

    def test_invalid_device(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.parse(["--config", "config.yaml", "--device", "invalid"])

    def test_invalid_integer_argument(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.parse(["--config", "config.yaml", "--epochs", "abc"])

    def test_help_argument(self):
        with redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as context:
                self.parse(["--help"])

        self.assertEqual(context.exception.code, 0)
        self.assertIn("--config", output.getvalue())


class TestLoadConfig(unittest.TestCase):
    """Test YAML configuration loading and validation."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.path = self.root / "config.yaml"
        self.config = create_test_config(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_config(self, content) -> None:
        """Serialize configuration content to YAML."""
        self.path.write_text(yaml.safe_dump(content), encoding="utf-8")

    def test_valid_config(self):
        self.write_config(self.config)

        self.assertEqual(train.load_config(self.path), self.config)

    def test_string_path(self):
        self.write_config(self.config)

        self.assertEqual(train.load_config(str(self.path)), self.config)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            train.load_config(self.root / "missing.yaml")

    def test_empty_file(self):
        self.path.write_text("", encoding="utf-8")

        with self.assertRaises(ValueError):
            train.load_config(self.path)

    def test_non_dictionary_config(self):
        for content in [[1, 2, 3], "invalid", 42, True]:
            with self.subTest(content=content):
                self.write_config(content)

                with self.assertRaises(ValueError):
                    train.load_config(self.path)

    def test_missing_required_sections(self):
        for section in self.config:
            with self.subTest(section=section):
                incomplete = copy.deepcopy(self.config)

                del incomplete[section]

                self.write_config(incomplete)

                with self.assertRaisesRegex(ValueError, section):
                    train.load_config(self.path)

    def test_invalid_yaml_syntax(self):
        self.path.write_text("model: [1, 2", encoding="utf-8")

        with self.assertRaises(yaml.YAMLError):
            train.load_config(self.path)


class TestSetSeed(unittest.TestCase):
    """Test random generator initialization."""

    def setUp(self):
        self.rng_state = capture_rng_state()

    def tearDown(self):
        restore_rng_state(self.rng_state)

    def test_python_reproducibility(self):
        train.set_seed(42)

        expected = random.random()

        train.set_seed(42)

        self.assertEqual(random.random(), expected)

    def test_numpy_reproducibility(self):
        train.set_seed(42)

        expected = np.random.rand(10)

        train.set_seed(42)

        np.testing.assert_array_equal(np.random.rand(10), expected)

    def test_torch_reproducibility(self):
        train.set_seed(42)

        expected = torch.rand(10)

        train.set_seed(42)

        self.assertTrue(torch.equal(torch.rand(10), expected))

    def test_different_seeds(self):
        train.set_seed(42)

        first = torch.rand(10)

        train.set_seed(43)

        second = torch.rand(10)

        self.assertFalse(torch.equal(first, second))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_reproducibility(self):
        train.set_seed(42)

        expected = torch.rand(10, device="cuda")

        train.set_seed(42)

        actual = torch.rand(10, device="cuda")

        self.assertTrue(torch.equal(actual, expected))


class TestResolveDevice(unittest.TestCase):
    """Test device selection and unavailable hardware handling."""

    def test_explicit_cpu(self):
        self.assertEqual(train.resolve_device("cpu"), torch.device("cpu"))

    def test_auto_without_cuda(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(train.resolve_device("auto"), torch.device("cpu"))

    def test_auto_with_cuda(self):
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(train.resolve_device("auto"), torch.device("cuda"))

    def test_explicit_cuda_available(self):
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(train.resolve_device("cuda"), torch.device("cuda"))

    def test_explicit_cuda_unavailable(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                train.resolve_device("cuda")

    def test_unsupported_device(self):
        with self.assertRaises(ValueError):
            train.resolve_device("invalid")


class TestApplyOverrides(unittest.TestCase):
    """Test command-line configuration overrides."""

    def setUp(self):
        self.config = create_test_config(Path("experiment"))

    def create_args(self, **overrides) -> argparse.Namespace:
        """Create an argument namespace with optional overrides."""
        values = {
            "device": None,
            "epochs": None,
            "num_workers": None,
            "checkpoint_dir": None,
            "results_dir": None,
        }

        values.update(overrides)

        return argparse.Namespace(**values)

    def test_no_overrides(self):
        result = train.apply_overrides(self.config, self.create_args())

        self.assertEqual(result, self.config)

    def test_device_override(self):
        result = train.apply_overrides(self.config, self.create_args(device="cuda"))

        self.assertEqual(result["training"]["device"], "cuda")

    def test_epochs_override(self):
        result = train.apply_overrides(self.config, self.create_args(epochs=30))

        self.assertEqual(result["training"]["epochs"], 30)

    def test_num_workers_override(self):
        result = train.apply_overrides(self.config, self.create_args(num_workers=2))

        self.assertEqual(result["data"]["num_workers"], 2)

    def test_zero_workers_override(self):
        self.config["data"]["num_workers"] = 2

        result = train.apply_overrides(self.config, self.create_args(num_workers=0))

        self.assertEqual(result["data"]["num_workers"], 0)

    def test_checkpoint_directory_override(self):
        args = self.create_args(checkpoint_dir=Path("new_checkpoints"))

        result = train.apply_overrides(self.config, args)

        self.assertEqual(result["output"]["checkpoint_dir"], "new_checkpoints")

    def test_results_directory_override(self):
        args = self.create_args(results_dir=Path("new_results"))

        result = train.apply_overrides(self.config, args)

        self.assertEqual(result["output"]["results_dir"], "new_results")

    def test_original_config_unchanged(self):
        original = copy.deepcopy(self.config)

        args = self.create_args(device="cuda", epochs=30, num_workers=2)

        train.apply_overrides(self.config, args)

        self.assertEqual(self.config, original)

    def test_deep_copy_independence(self):
        result = train.apply_overrides(self.config, self.create_args())

        result["model"]["base_channels"] = 64
        result["data"]["image_size"][0] = 128

        self.assertEqual(self.config["model"]["base_channels"], 8)
        self.assertEqual(self.config["data"]["image_size"], [32, 32])


class TestValidateResumeConfig(unittest.TestCase):
    """Test compatibility checks for resumed experiments."""

    def setUp(self):
        self.saved = create_test_config(Path("experiment"))
        self.current = copy.deepcopy(self.saved)

    def test_identical_configurations(self):
        self.assertIsNone(train.validate_resume_config(self.saved, self.current))

    def test_epochs_change_allowed(self):
        self.current["training"]["epochs"] = 30

        train.validate_resume_config(self.saved, self.current)

    def test_device_change_allowed(self):
        self.current["training"]["device"] = "cuda"

        train.validate_resume_config(self.saved, self.current)

    def test_output_change_allowed(self):
        self.current["output"]["results_dir"] = "new_results"

        train.validate_resume_config(self.saved, self.current)

    def test_incompatible_sections(self):
        changes = [
            ("experiment", "seed", 43),
            ("data", "batch_size", 4),
            ("model", "base_channels", 16),
            ("loss", "alpha", 0.7),
            ("optimizer", "learning_rate", 0.01),
        ]

        for section, key, value in changes:
            with self.subTest(section=section):
                current = copy.deepcopy(self.saved)

                current[section][key] = value

                with self.assertRaisesRegex(ValueError, section):
                    train.validate_resume_config(self.saved, current)

    def test_incompatible_training_settings(self):
        changes = {
            "amp": False,
            "threshold": 0.7,
            "early_stopping_patience": 10,
            "min_delta": 0.01,
            "monitor": "loss",
        }

        for key, value in changes.items():
            with self.subTest(setting=key):
                current = copy.deepcopy(self.saved)

                current["training"][key] = value

                with self.assertRaisesRegex(ValueError, "training"):
                    train.validate_resume_config(self.saved, current)

    def test_num_workers_change_rejected(self):
        self.current["data"]["num_workers"] = 2

        with self.assertRaisesRegex(ValueError, "data"):
            train.validate_resume_config(self.saved, self.current)

    def test_configurations_not_modified(self):
        saved_before = copy.deepcopy(self.saved)
        current_before = copy.deepcopy(self.current)

        train.validate_resume_config(self.saved, self.current)

        self.assertEqual(self.saved, saved_before)
        self.assertEqual(self.current, current_before)


class TestMain(unittest.TestCase):
    """Test training orchestration without expensive computation."""

    def setUp(self):
        self.rng_state = capture_rng_state()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.config = create_test_config(self.root)
        self.config_path = self.root / "config.yaml"

        self.checkpoint_dir = self.root / "checkpoints"
        self.results_dir = self.root / "results"

        images = torch.zeros(4, 3, 32, 32)
        masks = torch.zeros(4, 1, 32, 32)

        dataset = TensorDataset(images, masks)

        self.loaders = {
            "train": DataLoader(dataset, batch_size=2),
            "val": DataLoader(dataset, batch_size=2),
        }

        self.model = nn.Conv2d(3, 1, kernel_size=1)

        self.history = [
            {
                "epoch": 1,
                "train_loss": 0.6,
                "val_loss": 0.5,
                "val_macro_dice": 0.7,
                "best_score": 0.7,
            },
            {
                "epoch": 2,
                "train_loss": 0.5,
                "val_loss": 0.4,
                "val_macro_dice": 0.8,
                "best_score": 0.8,
            },
        ]

    def tearDown(self):
        self.temp_dir.cleanup()
        restore_rng_state(self.rng_state)

    def run_main(self, extra_args=None, model_side_effect=None):
        """Run the CLI with mocked data, model and training engine."""
        self.config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")

        arguments = ["train.py", "--config", str(self.config_path)]

        if extra_args is not None:
            arguments.extend(extra_args)

        with (
            patch("sys.argv", arguments),
            patch("scripts.train.create_dataloaders", return_value=self.loaders) as loaders_mock,
            patch("scripts.train.build_model", return_value=self.model, side_effect=model_side_effect) as model_mock,
            patch("scripts.train.fit", return_value=self.history) as fit_mock,
            redirect_stdout(io.StringIO()),
        ):
            train.main()

        return loaders_mock, model_mock, fit_mock

    def test_dataloader_configuration(self):
        loaders_mock, _, _ = self.run_main()

        loaders_mock.assert_called_once_with(
            root_dir=Path("."),
            image_size=(32, 32),
            batch_size=2,
            num_workers=0,
            pin_memory=False,
            augment_train=False,
            seed=42,
        )

    def test_model_configuration(self):
        """Verify that the model configuration is passed to the factory."""
        _, model_mock, _ = self.run_main()

        model_mock.assert_called_once_with(
            self.config["model"],
            initialize_pretrained=True,
        )

    def test_loss_configuration(self):
        self.config["loss"]["alpha"] = 0.7
        self.config["loss"]["epsilon"] = 1e-5

        with patch("scripts.train.BCEDiceLoss", wraps=train.BCEDiceLoss) as loss_mock:
            self.run_main()

        loss_mock.assert_called_once_with(alpha=0.7, epsilon=1e-5)

    def test_optimizer_configuration(self):
        self.config["optimizer"]["learning_rate"] = 0.002
        self.config["optimizer"]["weight_decay"] = 0.0002

        _, _, fit_mock = self.run_main()

        optimizer = fit_mock.call_args.kwargs["optimizer"]

        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.002)
        self.assertAlmostEqual(optimizer.param_groups[0]["weight_decay"], 0.0002)

    def test_fit_arguments(self):
        _, _, fit_mock = self.run_main()

        fit_mock.assert_called_once()

        arguments = fit_mock.call_args.kwargs

        self.assertIs(arguments["model"], self.model)
        self.assertIs(arguments["train_loader"], self.loaders["train"])
        self.assertIs(arguments["val_loader"], self.loaders["val"])
        self.assertEqual(arguments["device"], torch.device("cpu"))
        self.assertEqual(arguments["epochs"], 2)
        self.assertEqual(arguments["checkpoint_dir"], self.checkpoint_dir)
        self.assertEqual(arguments["threshold"], 0.5)
        self.assertEqual(arguments["patience"], 7)
        self.assertEqual(arguments["min_delta"], 0.0)
        self.assertEqual(arguments["monitor"], "macro_dice")
        self.assertIsNone(arguments["resume_from"])

    def test_amp_disabled_on_cpu(self):
        _, _, fit_mock = self.run_main()

        self.assertFalse(fit_mock.call_args.kwargs["amp"])

    def test_effective_config_export(self):
        self.run_main(["--epochs", "5"])

        path = self.results_dir / "config.yaml"

        self.assertTrue(path.is_file())

        saved = yaml.safe_load(path.read_text(encoding="utf-8"))

        self.assertEqual(saved["training"]["epochs"], 5)

    def test_history_export(self):
        self.run_main()

        path = self.results_dir / "history.csv"

        self.assertTrue(path.is_file())

        actual = pd.read_csv(path)
        expected = pd.DataFrame(self.history)

        pd.testing.assert_frame_equal(actual, expected)

    def test_unsupported_model(self):
        """Verify that unsupported architecture errors are propagated."""
        self.config["model"]["name"] = "invalid"

        with self.assertRaisesRegex(ValueError, "Unsupported model"):
            self.run_main(model_side_effect=ValueError("Unsupported model architecture: invalid"))

    def test_unsupported_loss(self):
        self.config["loss"]["name"] = "invalid"

        with self.assertRaisesRegex(ValueError, "Unsupported loss"):
            self.run_main()

    def test_unsupported_optimizer(self):
        self.config["optimizer"]["name"] = "invalid"

        with self.assertRaisesRegex(ValueError, "Unsupported optimizer"):
            self.run_main()

    def test_existing_checkpoint_protection(self):
        self.checkpoint_dir.mkdir()

        for filename in ["last.pt", "best.pt"]:
            with self.subTest(filename=filename):
                path = self.checkpoint_dir / filename

                path.touch()

                try:
                    with self.assertRaises(FileExistsError):
                        self.run_main()
                finally:
                    path.unlink()

    def test_valid_resume(self):
        """Verify training resumes without pretrained weight initialization."""
        self.checkpoint_dir.mkdir()

        last_path = self.checkpoint_dir / "last.pt"

        last_path.touch()
        (self.checkpoint_dir / "best.pt").touch()

        checkpoint = {"config": copy.deepcopy(self.config)}

        with patch("scripts.train.load_checkpoint", return_value=checkpoint):
            _, model_mock, fit_mock = self.run_main(["--resume", str(last_path), "--epochs", "4"])

        model_mock.assert_called_once_with(self.config["model"], initialize_pretrained=False)

        arguments = fit_mock.call_args.kwargs

        self.assertEqual(arguments["resume_from"], last_path)
        self.assertEqual(arguments["epochs"], 4)

    def test_resume_from_wrong_checkpoint(self):
        self.checkpoint_dir.mkdir()

        wrong_path = self.checkpoint_dir / "best.pt"

        wrong_path.touch()

        checkpoint = {"config": copy.deepcopy(self.config)}

        with patch("scripts.train.load_checkpoint", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "Resume from last.pt"):
                self.run_main(["--resume", str(wrong_path)])

    def test_resume_missing_best_checkpoint(self):
        self.checkpoint_dir.mkdir()

        last_path = self.checkpoint_dir / "last.pt"

        last_path.touch()

        checkpoint = {"config": copy.deepcopy(self.config)}

        with patch("scripts.train.load_checkpoint", return_value=checkpoint):
            with self.assertRaisesRegex(FileNotFoundError, "best checkpoint"):
                self.run_main(["--resume", str(last_path)])

    def test_resume_incompatible_configuration(self):
        self.checkpoint_dir.mkdir()

        last_path = self.checkpoint_dir / "last.pt"

        last_path.touch()
        (self.checkpoint_dir / "best.pt").touch()

        saved_config = copy.deepcopy(self.config)

        saved_config["model"]["base_channels"] = 64

        checkpoint = {"config": saved_config}

        with patch("scripts.train.load_checkpoint", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "model"):
                self.run_main(["--resume", str(last_path)])

    def test_deeplabv3plus_model_configuration(self):
        """Verify that DeepLabV3+ configuration is passed to the factory."""
        self.config["model"] = {
            "name": "deeplabv3plus",
            "in_channels": 3,
            "out_channels": 1,
            "output_stride": 16,
            "pretrained": False,
        }

        _, model_mock, _ = self.run_main()

        model_mock.assert_called_once_with(
            self.config["model"],
            initialize_pretrained=True,
        )

    def test_pretrained_model_configuration(self):
        """Verify that pretrained initialization is enabled for fresh training."""
        self.config["model"] = {
            "name": "deeplabv3plus",
            "in_channels": 3,
            "out_channels": 1,
            "output_stride": 16,
            "pretrained": True,
        }

        _, model_mock, _ = self.run_main()

        model_mock.assert_called_once_with(
            self.config["model"],
            initialize_pretrained=True,
        )

    def test_model_factory_runtime_error(self):
        """Verify that unexpected model construction errors are propagated."""
        with self.assertRaisesRegex(RuntimeError, "Model initialization failed"):
            self.run_main(
                model_side_effect=RuntimeError("Model initialization failed"),
            )


if __name__ == "__main__":
    unittest.main()
