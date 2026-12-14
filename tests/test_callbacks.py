"""Unit tests for training callbacks and checkpoint management."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.training.callbacks import (
    EarlyStopping,
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)


class TestEarlyStopping(unittest.TestCase):
    """Test early stopping behavior and state restoration."""

    def test_initial_state(self):
        stopping = EarlyStopping()

        self.assertIsNone(stopping.best_score)
        self.assertEqual(stopping.counter, 0)
        self.assertFalse(stopping.should_stop)

    def test_first_score_is_improvement(self):
        stopping = EarlyStopping()

        self.assertTrue(stopping.step(0.0))
        self.assertEqual(stopping.best_score, 0.0)

    def test_maximization(self):
        stopping = EarlyStopping(mode="max")

        stopping.step(0.4)

        self.assertTrue(stopping.step(0.5))
        self.assertEqual(stopping.best_score, 0.5)

    def test_minimization(self):
        stopping = EarlyStopping(mode="min")

        stopping.step(0.5)

        self.assertTrue(stopping.step(0.4))
        self.assertEqual(stopping.best_score, 0.4)

    def test_equal_score_is_not_improvement(self):
        stopping = EarlyStopping()

        stopping.step(0.5)

        self.assertFalse(stopping.step(0.5))
        self.assertEqual(stopping.counter, 1)

    def test_counter_increases(self):
        stopping = EarlyStopping()

        stopping.step(0.5)
        stopping.step(0.4)
        stopping.step(0.3)

        self.assertEqual(stopping.counter, 2)

    def test_counter_resets_after_improvement(self):
        stopping = EarlyStopping()

        stopping.step(0.5)
        stopping.step(0.4)
        stopping.step(0.6)

        self.assertEqual(stopping.counter, 0)
        self.assertEqual(stopping.best_score, 0.6)

    def test_patience_triggers_stop(self):
        stopping = EarlyStopping(patience=2)

        stopping.step(0.5)
        stopping.step(0.4)

        self.assertFalse(stopping.should_stop)

        stopping.step(0.3)

        self.assertTrue(stopping.should_stop)

    def test_min_delta_max_mode(self):
        stopping = EarlyStopping(min_delta=0.05)

        stopping.step(0.5)

        self.assertFalse(stopping.step(0.52))
        self.assertTrue(stopping.step(0.56))

    def test_min_delta_min_mode(self):
        stopping = EarlyStopping(min_delta=0.05, mode="min")

        stopping.step(0.5)

        self.assertFalse(stopping.step(0.48))
        self.assertTrue(stopping.step(0.44))

    def test_invalid_patience(self):
        for patience in [0, -1, 1.5, True]:
            with self.subTest(patience=patience):
                with self.assertRaises(ValueError):
                    EarlyStopping(patience=patience)

    def test_invalid_min_delta(self):
        for min_delta in [-0.1, float("nan"), float("inf")]:
            with self.subTest(min_delta=min_delta):
                with self.assertRaises(ValueError):
                    EarlyStopping(min_delta=min_delta)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            EarlyStopping(mode="invalid")

    def test_non_finite_scores(self):
        stopping = EarlyStopping()

        for score in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    stopping.step(score)

    def test_state_restoration(self):
        original = EarlyStopping(patience=2, min_delta=0.01)

        original.step(0.5)
        original.step(0.4)
        original.step(0.3)

        restored = EarlyStopping()
        restored.load_state_dict(original.state_dict())

        self.assertEqual(restored.state_dict(), original.state_dict())
        self.assertTrue(restored.should_stop)


class TestRNGState(unittest.TestCase):
    """Test random generator state capture and restoration."""

    def setUp(self):
        self.original_state = capture_rng_state()

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

    def tearDown(self):
        restore_rng_state(self.original_state)

    def test_python_rng_restoration(self):
        state = capture_rng_state()
        expected = random.random()

        restore_rng_state(state)

        self.assertEqual(random.random(), expected)

    def test_numpy_rng_restoration(self):
        state = capture_rng_state()
        expected = np.random.rand(10)

        restore_rng_state(state)

        np.testing.assert_array_equal(np.random.rand(10), expected)

    def test_torch_rng_restoration(self):
        state = capture_rng_state()
        expected = torch.rand(10)

        restore_rng_state(state)

        self.assertTrue(torch.equal(torch.rand(10), expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_rng_restoration(self):
        state = capture_rng_state()
        expected = torch.rand(10, device="cuda")

        restore_rng_state(state)

        actual = torch.rand(10, device="cuda")

        self.assertTrue(torch.equal(actual, expected))


class TestCheckpointManagement(unittest.TestCase):
    """Test checkpoint serialization and file management."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_checkpoint_creates_parent_directory(self):
        path = self.root / "nested" / "last.pt"

        save_checkpoint({"epoch": 1}, path)

        self.assertTrue(path.is_file())

    def test_save_checkpoint_returns_path(self):
        path = self.root / "last.pt"

        result = save_checkpoint({"epoch": 1}, path)

        self.assertEqual(result, path)

    def test_checkpoint_roundtrip(self):
        path = self.root / "last.pt"

        checkpoint = {
            "epoch": 3,
            "best_score": 0.85,
            "weights": torch.tensor([1.0, 2.0, 3.0]),
        }

        save_checkpoint(checkpoint, path)
        loaded = load_checkpoint(path)

        self.assertEqual(loaded["epoch"], 3)
        self.assertEqual(loaded["best_score"], 0.85)
        self.assertTrue(torch.equal(loaded["weights"], checkpoint["weights"]))

    def test_checkpoint_replacement(self):
        path = self.root / "last.pt"

        save_checkpoint({"epoch": 1}, path)
        save_checkpoint({"epoch": 2}, path)

        self.assertEqual(load_checkpoint(path)["epoch"], 2)

    def test_temporary_file_removed(self):
        path = self.root / "last.pt"

        save_checkpoint({"epoch": 1}, path)

        self.assertFalse(path.with_suffix(".pt.tmp").exists())

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.root / "missing.pt")

    def test_invalid_checkpoint_content(self):
        path = self.root / "invalid.pt"

        torch.save([1, 2, 3], path)

        with self.assertRaises(ValueError):
            load_checkpoint(path)

    def test_rng_state_checkpoint_roundtrip(self):
        path = self.root / "rng.pt"
        original_state = capture_rng_state()

        try:
            state = capture_rng_state()

            save_checkpoint({"rng_state": state}, path)

            expected = torch.rand(10)

            loaded = load_checkpoint(path)
            restore_rng_state(loaded["rng_state"])

            self.assertTrue(torch.equal(torch.rand(10), expected))
        finally:
            restore_rng_state(original_state)


if __name__ == "__main__":
    unittest.main()