"""Unit tests for the Kvasir-SEG PyTorch dataset."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.datasets.dataset import KvasirSegDataset
from src.datasets.transforms import SegmentationTransform


class TestKvasirSegDataset(unittest.TestCase):
    """Validate dataset loading, metadata and error handling."""

    def setUp(self) -> None:
        """Create a temporary dataset with synthetic image-mask pairs."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name) / "données médicales"
        self.image_dir = self.root / "data/raw/Kvasir-SEG/images"
        self.mask_dir = self.root / "data/raw/Kvasir-SEG/masks"
        self.split_dir = self.root / "data/splits"

        for directory in [self.image_dir, self.mask_dir, self.split_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        image = np.zeros((16, 24, 3), dtype=np.uint8)
        image[:, :, 2] = 255

        mask = np.zeros((16, 24), dtype=np.uint8)
        mask[4:12, 6:18] = 255

        for split in ["train", "val", "test"]:
            rows = []

            for index in range(3):
                image_id = f"{split}_{index}"
                filename = f"{image_id}.png"

                image_path = self.image_dir / filename
                mask_path = self.mask_dir / filename

                self._write_image(image_path, image)
                self._write_image(mask_path, mask)

                rows.append({
                    "image_id": image_id,
                    "image_path": image_path.relative_to(self.root).as_posix(),
                    "mask_path": mask_path.relative_to(self.root).as_posix(),
                    "split": split,
                    "positive_ratio": 0.25,
                })

            pd.DataFrame(rows).to_csv(self.split_dir / f"{split}.csv", index=False)

        self.transform = SegmentationTransform(image_size=(16, 24))

    @staticmethod
    def _write_image(path: Path, image: np.ndarray) -> None:
        """Encode and write an image to a Unicode-compatible path."""
        success, encoded = cv2.imencode(".png", image)

        if not success:
            raise RuntimeError("Unable to encode test image")

        encoded.tofile(path)

    def _dataset(self, split: str = "val") -> KvasirSegDataset:
        """Create a dataset using deterministic transformations."""
        return KvasirSegDataset(split=split, root_dir=self.root, transform=self.transform)

    def _read_csv(self, split: str = "val") -> pd.DataFrame:
        """Read a synthetic split CSV."""
        return pd.read_csv(self.split_dir / f"{split}.csv")

    def _write_csv(self, dataframe: pd.DataFrame, split: str = "val") -> None:
        """Overwrite a synthetic split CSV."""
        dataframe.to_csv(self.split_dir / f"{split}.csv", index=False)

    def test_dataset_length(self) -> None:
        self.assertEqual(len(self._dataset()), 3)

    def test_all_splits(self) -> None:
        for split in ["train", "val", "test"]:
            with self.subTest(split=split):
                dataset = self._dataset(split)

                self.assertEqual(dataset.split, split)
                self.assertEqual(len(dataset), 3)

    def test_sample_keys(self) -> None:
        sample = self._dataset()[0]

        self.assertEqual(set(sample), {"image", "mask", "image_id"})

    def test_sample_shapes(self) -> None:
        sample = self._dataset()[0]

        self.assertEqual(sample["image"].shape, (3, 16, 24))
        self.assertEqual(sample["mask"].shape, (1, 16, 24))

    def test_sample_dtypes(self) -> None:
        sample = self._dataset()[0]

        self.assertEqual(sample["image"].dtype, torch.float32)
        self.assertEqual(sample["mask"].dtype, torch.float32)

    def test_image_id(self) -> None:
        self.assertEqual(self._dataset()[1]["image_id"], "val_1")

    def test_bgr_to_rgb_conversion(self) -> None:
        image = self._dataset()[0]["image"]

        self.assertTrue((image[0] == 1).all().item())
        self.assertTrue((image[1:] == 0).all().item())

    def test_binary_mask(self) -> None:
        mask = self._dataset()[0]["mask"]

        self.assertEqual(torch.unique(mask).tolist(), [0.0, 1.0])
        self.assertAlmostEqual(mask.mean().item(), 0.25, places=6)

    def test_unicode_paths(self) -> None:
        self.assertIn("données médicales", str(self.root))
        self.assertEqual(self._dataset()[0]["image_id"], "val_0")

    def test_windows_style_relative_paths(self) -> None:
        dataframe = self._read_csv()

        for column in ["image_path", "mask_path"]:
            dataframe[column] = dataframe[column].str.replace("/", "\\", regex=False)

        self._write_csv(dataframe)

        self.assertEqual(self._dataset()[0]["image_id"], "val_0")

    def test_metadata_preserved(self) -> None:
        dataset = self._dataset()

        self.assertIn("positive_ratio", dataset.dataframe.columns)

    def test_default_training_transform(self) -> None:
        dataset = KvasirSegDataset(split="train", root_dir=self.root)

        self.assertTrue(dataset.transform.training)

    def test_default_evaluation_transform(self) -> None:
        for split in ["val", "test"]:
            with self.subTest(split=split):
                dataset = KvasirSegDataset(split=split, root_dir=self.root)

                self.assertFalse(dataset.transform.training)

    def test_custom_transform(self) -> None:
        transform = SegmentationTransform(image_size=(32, 48))
        dataset = KvasirSegDataset(split="val", root_dir=self.root, transform=transform)

        self.assertEqual(dataset[0]["image"].shape, (3, 32, 48))

    def test_evaluation_determinism(self) -> None:
        dataset = self._dataset()

        first = dataset[0]
        second = dataset[0]

        torch.testing.assert_close(first["image"], second["image"])
        torch.testing.assert_close(first["mask"], second["mask"])

    def test_invalid_split(self) -> None:
        with self.assertRaises(ValueError):
            self._dataset("invalid")

    def test_missing_csv(self) -> None:
        (self.split_dir / "val.csv").unlink()

        with self.assertRaises(FileNotFoundError):
            self._dataset()

    def test_missing_required_column(self) -> None:
        dataframe = self._read_csv().drop(columns=["image_id"])
        self._write_csv(dataframe)

        with self.assertRaises(ValueError):
            self._dataset()

    def test_empty_csv(self) -> None:
        dataframe = self._read_csv().iloc[:0]
        self._write_csv(dataframe)

        with self.assertRaises(ValueError):
            self._dataset()

    def test_missing_required_value(self) -> None:
        dataframe = self._read_csv()
        dataframe.loc[0, "image_path"] = None
        self._write_csv(dataframe)

        with self.assertRaises(ValueError):
            self._dataset()

    def test_blank_required_value(self) -> None:
        dataframe = self._read_csv()
        dataframe.loc[0, "image_id"] = "   "
        self._write_csv(dataframe)

        with self.assertRaises(ValueError):
            self._dataset()

    def test_duplicate_image_ids(self) -> None:
        dataframe = self._read_csv()
        dataframe.loc[1, "image_id"] = dataframe.loc[0, "image_id"]
        self._write_csv(dataframe)

        with self.assertRaises(ValueError):
            self._dataset()

    def test_unexpected_split(self) -> None:
        dataframe = self._read_csv()
        dataframe.loc[0, "split"] = "train"
        self._write_csv(dataframe)

        with self.assertRaises(ValueError):
            self._dataset()

    def test_invalid_transform(self) -> None:
        with self.assertRaises(TypeError):
            KvasirSegDataset(split="val", root_dir=self.root, transform=123)

    def test_missing_image(self) -> None:
        (self.image_dir / "val_0.png").unlink()

        dataset = self._dataset()

        with self.assertRaises(FileNotFoundError):
            dataset[0]

    def test_missing_mask(self) -> None:
        (self.mask_dir / "val_0.png").unlink()

        with self.assertRaises(FileNotFoundError):
            self._dataset()[0]

    def test_empty_image_file(self) -> None:
        (self.image_dir / "val_0.png").write_bytes(b"")

        with self.assertRaises(ValueError):
            self._dataset()[0]

    def test_corrupted_image_file(self) -> None:
        (self.image_dir / "val_0.png").write_bytes(b"invalid image content")

        with self.assertRaises(ValueError):
            self._dataset()[0]

    def test_mismatched_image_mask_dimensions(self) -> None:
        mask = np.zeros((4, 6), dtype=np.uint8)
        self._write_image(self.mask_dir / "val_0.png", mask)

        with self.assertRaises(ValueError):
            self._dataset()[0]

    def test_out_of_bounds_index(self) -> None:
        dataset = self._dataset()

        with self.assertRaises(IndexError):
            dataset[len(dataset)]


if __name__ == "__main__":
    unittest.main()