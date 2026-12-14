"""Unit tests for segmentation DataLoader construction."""

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import Dataset, RandomSampler, SequentialSampler

from src.datasets.dataloaders import create_dataloaders, seed_worker


class SyntheticSegmentationDataset(Dataset):
    """Provide deterministic synthetic samples for DataLoader tests."""

    SIZES = {"train": 10, "val": 5, "test": 7}

    def __init__(self, split, root_dir=".", transform=None):
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return self.SIZES[self.split]

    def __getitem__(self, index: int) -> dict:
        height, width = self.transform.image_size

        return {
            "image": torch.full((3, height, width), index / 10, dtype=torch.float32),
            "mask": torch.zeros((1, height, width), dtype=torch.float32),
            "image_id": f"{self.split}_{index}",
        }


class TestDataLoaders(unittest.TestCase):
    """Validate DataLoader configuration and reproducibility."""

    def setUp(self) -> None:
        """Replace disk-backed datasets with synthetic datasets."""
        patcher = patch("src.datasets.dataloaders.KvasirSegDataset", SyntheticSegmentationDataset)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _create(self, **kwargs) -> dict:
        """Create lightweight DataLoaders with configurable parameters."""
        configuration = {
            "image_size": (16, 24),
            "batch_size": 4,
            "num_workers": 0,
            "seed": 42,
        }

        configuration.update(kwargs)

        return create_dataloaders(**configuration)

    @staticmethod
    def _collect_ids(dataloader) -> list[str]:
        """Collect sample identifiers in iteration order."""
        return [image_id for batch in dataloader for image_id in batch["image_id"]]

    def test_loader_keys(self) -> None:
        self.assertEqual(set(self._create()), {"train", "val", "test"})

    def test_dataset_sizes(self) -> None:
        for split, loader in self._create().items():
            self.assertEqual(len(loader.dataset), SyntheticSegmentationDataset.SIZES[split])

    def test_number_of_batches(self) -> None:
        loaders = self._create()

        self.assertEqual(len(loaders["train"]), 3)
        self.assertEqual(len(loaders["val"]), 2)
        self.assertEqual(len(loaders["test"]), 2)

    def test_batch_shapes(self) -> None:
        batch = next(iter(self._create()["train"]))

        self.assertEqual(batch["image"].shape, (4, 3, 16, 24))
        self.assertEqual(batch["mask"].shape, (4, 1, 16, 24))

    def test_batch_dtypes(self) -> None:
        batch = next(iter(self._create()["train"]))

        self.assertEqual(batch["image"].dtype, torch.float32)
        self.assertEqual(batch["mask"].dtype, torch.float32)

    def test_batch_identifiers(self) -> None:
        batch = next(iter(self._create()["train"]))

        self.assertEqual(len(batch["image_id"]), 4)
        self.assertEqual(len(set(batch["image_id"])), 4)

    def test_train_sampler(self) -> None:
        self.assertIsInstance(self._create()["train"].sampler, RandomSampler)

    def test_evaluation_samplers(self) -> None:
        loaders = self._create()

        for split in ["val", "test"]:
            self.assertIsInstance(loaders[split].sampler, SequentialSampler)

    def test_train_augmentation(self) -> None:
        self.assertTrue(self._create()["train"].dataset.transform.training)

    def test_evaluation_augmentation_disabled(self) -> None:
        loaders = self._create()

        for split in ["val", "test"]:
            self.assertFalse(loaders[split].dataset.transform.training)

    def test_disable_training_augmentation(self) -> None:
        loaders = self._create(augment_train=False)

        self.assertFalse(loaders["train"].dataset.transform.training)
        self.assertIsInstance(loaders["train"].sampler, RandomSampler)

    def test_drop_last_disabled(self) -> None:
        for loader in self._create().values():
            self.assertFalse(loader.drop_last)

    def test_incomplete_batches(self) -> None:
        loaders = self._create()

        expected_sizes = {
            "train": [4, 4, 2],
            "val": [4, 1],
            "test": [4, 3],
        }

        for split, loader in loaders.items():
            sizes = [batch["image"].shape[0] for batch in loader]

            self.assertEqual(sizes, expected_sizes[split])

    def test_all_samples_are_used(self) -> None:
        for split, loader in self._create().items():
            ids = self._collect_ids(loader)

            self.assertEqual(len(ids), len(loader.dataset))
            self.assertEqual(len(set(ids)), len(loader.dataset))

    def test_evaluation_order(self) -> None:
        loaders = self._create()

        for split in ["val", "test"]:
            expected = [f"{split}_{index}" for index in range(len(loaders[split].dataset))]

            self.assertEqual(self._collect_ids(loaders[split]), expected)

    def test_same_seed_same_order(self) -> None:
        first = self._collect_ids(self._create(seed=42)["train"])
        second = self._collect_ids(self._create(seed=42)["train"])

        self.assertEqual(first, second)

    def test_different_seeds_different_order(self) -> None:
        first = self._collect_ids(self._create(seed=42)["train"])
        second = self._collect_ids(self._create(seed=123)["train"])

        self.assertNotEqual(first, second)

    def test_independent_generators(self) -> None:
        loaders = self._create()

        self.assertIsNot(loaders["train"].generator, loaders["val"].generator)
        self.assertIsNot(loaders["train"].generator, loaders["test"].generator)
        self.assertIsNot(loaders["val"].generator, loaders["test"].generator)

    def test_evaluation_does_not_change_train_order(self) -> None:
        first = self._create()
        second = self._create()

        self._collect_ids(second["val"])
        self._collect_ids(second["test"])

        self.assertEqual(self._collect_ids(first["train"]), self._collect_ids(second["train"]))

    def test_generator_seeds(self) -> None:
        loaders = self._create(seed=42)

        self.assertEqual(loaders["train"].generator.initial_seed(), 42)
        self.assertEqual(loaders["val"].generator.initial_seed(), 43)
        self.assertEqual(loaders["test"].generator.initial_seed(), 44)

    def test_zero_workers_configuration(self) -> None:
        for loader in self._create(num_workers=0).values():
            self.assertEqual(loader.num_workers, 0)
            self.assertFalse(loader.persistent_workers)

    def test_multiple_workers_configuration(self) -> None:
        for loader in self._create(num_workers=2).values():
            self.assertEqual(loader.num_workers, 2)
            self.assertTrue(loader.persistent_workers)

    def test_pin_memory_configuration(self) -> None:
        for loader in self._create(pin_memory=True).values():
            self.assertTrue(loader.pin_memory)

    def test_worker_initialization_function(self) -> None:
        for loader in self._create().values():
            self.assertIs(loader.worker_init_fn, seed_worker)

    def test_invalid_batch_size(self) -> None:
        for value in [0, -1, True, 2.5, "8"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self._create(batch_size=value)

    def test_invalid_num_workers(self) -> None:
        for value in [-1, True, 1.5, "2"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self._create(num_workers=value)

    def test_invalid_seed(self) -> None:
        for value in [-1, True, 2**32, 1.5, "42"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self._create(seed=value)

    def test_invalid_boolean_parameters(self) -> None:
        with self.assertRaises(TypeError):
            self._create(pin_memory="yes")

        with self.assertRaises(TypeError):
            self._create(augment_train=1)

    def test_invalid_image_size(self) -> None:
        with self.assertRaises(ValueError):
            self._create(image_size=(0, 32))


class TestSeedWorker(unittest.TestCase):
    """Validate reproducible initialization of worker random generators."""

    def test_worker_seed_reproducibility(self) -> None:
        with patch("src.datasets.dataloaders.torch.initial_seed", return_value=42):
            seed_worker(0)

            first_python = random.random()
            first_numpy = np.random.random()

            seed_worker(0)

            self.assertEqual(random.random(), first_python)
            self.assertEqual(np.random.random(), first_numpy)

    def test_worker_seed_modulo(self) -> None:
        with patch("src.datasets.dataloaders.torch.initial_seed", return_value=2**32 + 42):
            seed_worker(0)

            actual_python = random.random()
            actual_numpy = np.random.random()

        expected_python = random.Random(42).random()
        expected_numpy = np.random.RandomState(42).random_sample()

        self.assertEqual(actual_python, expected_python)
        self.assertEqual(actual_numpy, expected_numpy)


if __name__ == "__main__":
    unittest.main()