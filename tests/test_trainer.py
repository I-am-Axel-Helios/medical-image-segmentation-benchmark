
"""Unit tests for the binary segmentation training engine."""

import copy
import io
import math
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.training.callbacks import capture_rng_state, load_checkpoint, restore_rng_state
from src.training.losses import BCEDiceLoss
from src.training.trainer import EpochAccumulator, fit, train_one_epoch, validate_one_epoch


class SyntheticSegmentationDataset(Dataset):
    """Provide deterministic synthetic image-mask pairs."""

    def __init__(self, num_samples: int = 5) -> None:
        generator = torch.Generator().manual_seed(42)

        self.images = torch.rand(num_samples, 3, 8, 8, generator=generator)
        self.masks = (self.images[:, :1] > 0.5).float()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        return {
            "image": self.images[index],
            "mask": self.masks[index],
            "image_id": str(index),
        }


class TinySegmentationModel(nn.Module):
    """Provide a lightweight segmentation model for engine tests."""

    def __init__(self) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Conv2d(4, 1, kernel_size=1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class NonFiniteLoss(nn.Module):
    """Return a non-finite loss for error-handling tests."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return logits.mean() * float("nan")


def create_test_loader(num_samples: int = 5, batch_size: int = 2, shuffle: bool = False) -> DataLoader:
    """Create a deterministic synthetic DataLoader."""
    generator = torch.Generator().manual_seed(42)

    return DataLoader(
        SyntheticSegmentationDataset(num_samples),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


class TestEpochAccumulator(unittest.TestCase):
    """Test loss aggregation and segmentation metrics."""

    def setUp(self):
        self.accumulator = EpochAccumulator()

        self.logits = torch.tensor([
            [[[10.0, -10.0], [10.0, -10.0]]],
            [[[10.0, -10.0], [-10.0, -10.0]]],
        ])

        self.targets = torch.tensor([
            [[[1.0, 1.0], [0.0, 0.0]]],
            [[[1.0, 0.0], [0.0, 0.0]]],
        ])

    def test_initial_state(self):
        self.assertEqual(self.accumulator.num_samples, 0)
        self.assertEqual(self.accumulator.num_batches, 0)
        self.assertEqual(self.accumulator.loss_sum, 0.0)

    def test_confusion_counts(self):
        self.accumulator.update(self.logits, self.targets, 0.5)

        results = self.accumulator.compute()

        self.assertEqual(results["tp"], 2)
        self.assertEqual(results["tn"], 4)
        self.assertEqual(results["fp"], 1)
        self.assertEqual(results["fn"], 1)

    def test_macro_dice(self):
        self.accumulator.update(self.logits, self.targets, 0.5)

        self.assertAlmostEqual(self.accumulator.compute()["macro_dice"], 0.75)

    def test_micro_dice(self):
        self.accumulator.update(self.logits, self.targets, 0.5)

        self.assertAlmostEqual(self.accumulator.compute()["micro_dice"], 2 / 3)

    def test_macro_iou(self):
        self.accumulator.update(self.logits, self.targets, 0.5)

        self.assertAlmostEqual(self.accumulator.compute()["macro_iou"], 2 / 3)

    def test_micro_iou(self):
        self.accumulator.update(self.logits, self.targets, 0.5)

        self.assertAlmostEqual(self.accumulator.compute()["micro_iou"], 0.5)

    def test_sample_weighted_loss(self):
        self.accumulator.update(self.logits, self.targets, 0.2)
        self.accumulator.update(self.logits[:1], self.targets[:1], 0.8)

        results = self.accumulator.compute()

        self.assertAlmostEqual(results["loss"], 0.4)
        self.assertEqual(results["num_samples"], 3)
        self.assertEqual(results["num_batches"], 2)

    def test_multiple_batch_aggregation(self):
        self.accumulator.update(self.logits[:1], self.targets[:1], 0.5)
        self.accumulator.update(self.logits[1:], self.targets[1:], 0.5)

        results = self.accumulator.compute()

        self.assertAlmostEqual(results["macro_dice"], 0.75)
        self.assertAlmostEqual(results["micro_dice"], 2 / 3)

    def test_threshold_equality(self):
        logits = torch.zeros(1, 1, 2, 2)
        targets = torch.ones_like(logits)

        self.accumulator.update(logits, targets, 0.5)

        self.assertEqual(self.accumulator.compute()["tp"], 4)

    def test_custom_threshold(self):
        accumulator = EpochAccumulator(threshold=0.8)

        logits = torch.zeros(1, 1, 2, 2)
        targets = torch.ones_like(logits)

        accumulator.update(logits, targets, 0.5)

        self.assertEqual(accumulator.compute()["fn"], 4)

    def test_invalid_threshold(self):
        for threshold in [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")]:
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    EpochAccumulator(threshold=threshold)

    def test_empty_accumulator(self):
        with self.assertRaises(ValueError):
            self.accumulator.compute()

    def test_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            self.accumulator.update(self.logits, self.targets[:1], 0.5)

    def test_invalid_tensor_dimensions(self):
        logits = torch.zeros(2, 2, 2)

        with self.assertRaises(ValueError):
            self.accumulator.update(logits, logits, 0.5)

    def test_invalid_channel_count(self):
        logits = torch.zeros(2, 3, 2, 2)

        with self.assertRaises(ValueError):
            self.accumulator.update(logits, logits, 0.5)

    def test_empty_batch(self):
        logits = torch.empty(0, 1, 2, 2)

        with self.assertRaises(ValueError):
            self.accumulator.update(logits, logits, 0.5)

    def test_non_finite_loss(self):
        for loss in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(loss=loss):
                with self.assertRaises(ValueError):
                    self.accumulator.update(self.logits, self.targets, loss)


class TestTrainOneEpoch(unittest.TestCase):
    """Test training behavior and optimizer updates."""

    def setUp(self):
        self.rng_state = capture_rng_state()

        torch.manual_seed(42)

        self.device = torch.device("cpu")
        self.model = TinySegmentationModel()
        self.criterion = BCEDiceLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.loader = create_test_loader()

    def tearDown(self):
        restore_rng_state(self.rng_state)

    def run_epoch(self, **kwargs):
        """Execute one training epoch with the test components."""
        return train_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            self.optimizer,
            self.device,
            **kwargs,
        )

    def test_parameters_are_updated(self):
        before = [parameter.detach().clone() for parameter in self.model.parameters()]

        self.run_epoch()

        changed = any(
            not torch.equal(previous, current)
            for previous, current in zip(before, self.model.parameters())
        )

        self.assertTrue(changed)

    def test_gradients_are_finite(self):
        self.run_epoch()

        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_model_training_mode(self):
        self.model.eval()

        self.run_epoch()

        self.assertTrue(self.model.training)

    def test_sample_and_batch_counts(self):
        results = self.run_epoch()

        self.assertEqual(results["num_samples"], 5)
        self.assertEqual(results["num_batches"], 3)

    def test_pixel_count(self):
        results = self.run_epoch()

        count = sum(results[name] for name in ["tp", "tn", "fp", "fn"])

        self.assertEqual(count, 5 * 8 * 8)

    def test_loss_is_finite(self):
        results = self.run_epoch()

        self.assertTrue(math.isfinite(results["loss"]))
        self.assertGreaterEqual(results["loss"], 0.0)

    def test_metrics_are_bounded(self):
        results = self.run_epoch()

        for name, value in results.items():
            if name.startswith(("macro_", "micro_")):
                with self.subTest(metric=name):
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)

    def test_duration_is_non_negative(self):
        results = self.run_epoch()

        self.assertGreaterEqual(results["duration_seconds"], 0.0)

    def test_empty_dataloader(self):
        self.loader = create_test_loader(num_samples=0)

        with self.assertRaises(ValueError):
            self.run_epoch()

    def test_non_finite_loss(self):
        self.criterion = NonFiniteLoss()

        with self.assertRaises(FloatingPointError):
            self.run_epoch()

    def test_amp_requested_on_cpu(self):
        results = self.run_epoch(amp=True)

        self.assertTrue(math.isfinite(results["loss"]))

    def test_cuda_amp_requires_scaler(self):
        self.device = torch.device("cuda")

        with self.assertRaises(ValueError):
            self.run_epoch(amp=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_amp_training(self):
        self.device = torch.device("cuda")
        self.model.to(self.device)
        self.criterion.to(self.device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        scaler = torch.amp.GradScaler("cuda", enabled=True)

        results = self.run_epoch(amp=True, scaler=scaler)

        self.assertTrue(math.isfinite(results["loss"]))
        self.assertEqual(results["num_samples"], 5)


class TestValidateOneEpoch(unittest.TestCase):
    """Test evaluation without model state modification."""

    def setUp(self):
        self.rng_state = capture_rng_state()

        torch.manual_seed(42)

        self.device = torch.device("cpu")
        self.model = TinySegmentationModel()
        self.criterion = BCEDiceLoss()
        self.loader = create_test_loader()

    def tearDown(self):
        restore_rng_state(self.rng_state)

    def run_epoch(self, **kwargs):
        """Execute one validation epoch with the test components."""
        return validate_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            self.device,
            **kwargs,
        )

    def test_model_state_unchanged(self):
        before = copy.deepcopy(self.model.state_dict())

        self.run_epoch()

        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))

    def test_no_gradients_created(self):
        self.run_epoch()

        for parameter in self.model.parameters():
            self.assertIsNone(parameter.grad)

    def test_model_evaluation_mode(self):
        self.model.train()

        self.run_epoch()

        self.assertFalse(self.model.training)

    def test_sample_and_batch_counts(self):
        results = self.run_epoch()

        self.assertEqual(results["num_samples"], 5)
        self.assertEqual(results["num_batches"], 3)

    def test_pixel_count(self):
        results = self.run_epoch()

        count = sum(results[name] for name in ["tp", "tn", "fp", "fn"])

        self.assertEqual(count, 5 * 8 * 8)

    def test_loss_is_finite(self):
        results = self.run_epoch()

        self.assertTrue(math.isfinite(results["loss"]))

    def test_deterministic_evaluation(self):
        first = self.run_epoch()
        second = self.run_epoch()

        first.pop("duration_seconds")
        second.pop("duration_seconds")

        self.assertEqual(first, second)

    def test_empty_dataloader(self):
        self.loader = create_test_loader(num_samples=0)

        with self.assertRaises(ValueError):
            self.run_epoch()

    def test_non_finite_loss(self):
        self.criterion = NonFiniteLoss()

        with self.assertRaises(FloatingPointError):
            self.run_epoch()

    def test_amp_requested_on_cpu(self):
        results = self.run_epoch(amp=True)

        self.assertTrue(math.isfinite(results["loss"]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_amp_validation(self):
        self.device = torch.device("cuda")
        self.model.to(self.device)
        self.criterion.to(self.device)

        results = self.run_epoch(amp=True)

        self.assertTrue(math.isfinite(results["loss"]))
        self.assertEqual(results["num_samples"], 5)


class TestFit(unittest.TestCase):
    """Test multi-epoch orchestration and checkpoint restoration."""

    def setUp(self):
        self.rng_state = capture_rng_state()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.device = torch.device("cpu")
        self.config = {"experiment": {"name": "unit_test", "seed": 42}}

        self.reset_components()

    def tearDown(self):
        self.temp_dir.cleanup()
        restore_rng_state(self.rng_state)

    def reset_components(self):
        """Reinitialize deterministic training components."""
        torch.manual_seed(42)

        self.model = TinySegmentationModel()
        self.criterion = BCEDiceLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        self.train_loader = create_test_loader(shuffle=True)
        self.val_loader = create_test_loader()

    def run_fit(self, epochs: int = 2, directory: str = "experiment", **kwargs):
        """Execute training while suppressing console output."""
        with redirect_stdout(io.StringIO()):
            return fit(
                model=self.model,
                train_loader=self.train_loader,
                val_loader=self.val_loader,
                criterion=self.criterion,
                optimizer=self.optimizer,
                device=self.device,
                epochs=epochs,
                checkpoint_dir=self.root / directory,
                config=self.config,
                **kwargs,
            )

    def test_history_length(self):
        history = self.run_fit(epochs=2)

        self.assertEqual(len(history), 2)
        self.assertEqual([row["epoch"] for row in history], [1, 2])

    def test_history_contains_metrics(self):
        history = self.run_fit(epochs=1)

        expected_keys = [
            "epoch",
            "train_loss",
            "val_loss",
            "train_macro_dice",
            "val_macro_dice",
            "learning_rate",
            "best_score",
            "improved",
            "early_stopping_counter",
        ]

        for key in expected_keys:
            self.assertIn(key, history[0])

    def test_checkpoints_created(self):
        self.run_fit(epochs=1)

        self.assertTrue((self.root / "experiment" / "last.pt").is_file())
        self.assertTrue((self.root / "experiment" / "best.pt").is_file())

    def test_last_checkpoint_epoch(self):
        self.run_fit(epochs=2)

        checkpoint = load_checkpoint(self.root / "experiment" / "last.pt")

        self.assertEqual(checkpoint["epoch"], 2)

    def test_best_checkpoint_selection(self):
        history = self.run_fit(epochs=3)

        expected_epoch = max(history, key=lambda row: row["val_macro_dice"])["epoch"]
        checkpoint = load_checkpoint(self.root / "experiment" / "best.pt")

        self.assertEqual(checkpoint["epoch"], expected_epoch)

    def test_checkpoint_configuration(self):
        self.run_fit(epochs=1)

        checkpoint = load_checkpoint(self.root / "experiment" / "last.pt")

        self.assertEqual(checkpoint["config"], self.config)

    def test_checkpoint_contains_training_states(self):
        self.run_fit(epochs=1)

        checkpoint = load_checkpoint(self.root / "experiment" / "last.pt")

        expected_keys = [
            "model_state_dict",
            "optimizer_state_dict",
            "scaler_state_dict",
            "early_stopping_state",
            "rng_state",
            "dataloader_rng_states",
            "history",
        ]

        for key in expected_keys:
            self.assertIn(key, checkpoint)

    def test_early_stopping(self):
        validation_results = {"loss": 0.5, "macro_dice": 0.6}

        with patch("src.training.trainer.validate_one_epoch", return_value=validation_results):
            history = self.run_fit(epochs=10, patience=2)

        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1]["early_stopping_counter"], 2)

    def test_loss_monitor_minimization(self):
        validation_results = [
            {"loss": 0.5, "macro_dice": 0.6},
            {"loss": 0.4, "macro_dice": 0.5},
            {"loss": 0.6, "macro_dice": 0.7},
        ]

        with patch("src.training.trainer.validate_one_epoch", side_effect=validation_results):
            self.run_fit(epochs=3, monitor="loss")

        checkpoint = load_checkpoint(self.root / "experiment" / "best.pt")

        self.assertEqual(checkpoint["epoch"], 2)
        self.assertAlmostEqual(checkpoint["best_score"], 0.4)

    def test_invalid_epochs(self):
        for epochs in [0, -1, 1.5, True]:
            with self.subTest(epochs=epochs):
                with self.assertRaises(ValueError):
                    self.run_fit(epochs=epochs)

    def test_unknown_monitor(self):
        with self.assertRaises(KeyError):
            self.run_fit(epochs=1, monitor="unknown_metric")

    def test_resume_history(self):
        self.run_fit(epochs=2)

        checkpoint_path = self.root / "experiment" / "last.pt"

        self.reset_components()

        history = self.run_fit(epochs=4, resume_from=checkpoint_path)

        self.assertEqual(len(history), 4)
        self.assertEqual([row["epoch"] for row in history], [1, 2, 3, 4])

    def test_resume_completed_training(self):
        original_history = self.run_fit(epochs=2)

        checkpoint_path = self.root / "experiment" / "last.pt"

        self.reset_components()

        restored_history = self.run_fit(epochs=2, resume_from=checkpoint_path)

        self.assertEqual(original_history, restored_history)

    def test_resume_after_early_stopping(self):
        validation_results = {"loss": 0.5, "macro_dice": 0.6}

        with patch("src.training.trainer.validate_one_epoch", return_value=validation_results):
            original_history = self.run_fit(epochs=10, patience=1)

        checkpoint_path = self.root / "experiment" / "last.pt"

        self.reset_components()

        restored_history = self.run_fit(epochs=10, patience=1, resume_from=checkpoint_path)

        self.assertEqual(len(original_history), 2)
        self.assertEqual(original_history, restored_history)

    def test_resume_reproducibility(self):
        self.run_fit(epochs=2, directory="resumed")

        checkpoint_path = self.root / "resumed" / "last.pt"

        self.reset_components()

        resumed_history = self.run_fit(
            epochs=4,
            directory="resumed",
            resume_from=checkpoint_path,
        )

        resumed_state = copy.deepcopy(self.model.state_dict())

        self.reset_components()

        continuous_history = self.run_fit(epochs=4, directory="continuous")

        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(resumed_state[name], value))

        for resumed, continuous in zip(resumed_history, continuous_history):
            resumed_metrics = {
                key: value for key, value in resumed.items()
                if not key.endswith("duration_seconds")
            }

            continuous_metrics = {
                key: value for key, value in continuous.items()
                if not key.endswith("duration_seconds")
            }

            self.assertEqual(resumed_metrics, continuous_metrics)


if __name__ == "__main__":
    unittest.main()
