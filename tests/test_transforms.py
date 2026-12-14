"""Unit tests for paired segmentation transformations."""

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.datasets.transforms import SegmentationTransform


class TestSegmentationTransform(unittest.TestCase):
    """Validate image and mask preprocessing and augmentation."""

    def setUp(self) -> None:
        """Create a deterministic asymmetric image and mask."""
        self.image = np.zeros((8, 12, 3), dtype=np.uint8)
        self.mask = np.zeros((8, 12), dtype=np.uint8)

        self.image[1:4, 2:5] = 255
        self.mask[1:4, 2:5] = 255

        self.transform = SegmentationTransform(image_size=(8, 12))

    def test_default_configuration(self) -> None:
        transform = SegmentationTransform()

        self.assertEqual(transform.image_size, (256, 256))
        self.assertFalse(transform.training)

    def test_output_shapes(self) -> None:
        transform = SegmentationTransform(image_size=(32, 48))
        image, mask = transform(self.image, self.mask)

        self.assertEqual(image.shape, (3, 32, 48))
        self.assertEqual(mask.shape, (1, 32, 48))

    def test_output_dtypes(self) -> None:
        image, mask = self.transform(self.image, self.mask)

        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(mask.dtype, torch.float32)

    def test_image_normalization(self) -> None:
        image, _ = self.transform(self.image, self.mask)

        self.assertEqual(image.min().item(), 0.0)
        self.assertEqual(image.max().item(), 1.0)

    def test_intermediate_intensity_normalization(self) -> None:
        image = np.full_like(self.image, 128)
        image_tensor, _ = self.transform(image, self.mask)

        self.assertAlmostEqual(image_tensor.mean().item(), 128 / 255, places=6)

    def test_binary_mask_values(self) -> None:
        _, mask = self.transform(self.image, self.mask)

        self.assertEqual(torch.unique(mask).tolist(), [0.0, 1.0])

    def test_mask_threshold(self) -> None:
        image = np.zeros((1, 6, 3), dtype=np.uint8)
        mask = np.array([[0, 1, 126, 127, 128, 255]], dtype=np.uint8)

        transform = SegmentationTransform(image_size=(1, 6))
        _, actual = transform(image, mask)

        expected = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]]])

        torch.testing.assert_close(actual, expected)

    def test_mask_resize_preserves_classes(self) -> None:
        transform = SegmentationTransform(image_size=(31, 47))
        _, mask = transform(self.image, self.mask)

        self.assertEqual(torch.unique(mask).tolist(), [0.0, 1.0])

    def test_empty_mask(self) -> None:
        _, mask = self.transform(self.image, np.zeros_like(self.mask))

        self.assertEqual(mask.sum().item(), 0.0)

    def test_full_mask(self) -> None:
        _, mask = self.transform(self.image, np.full_like(self.mask, 255))

        self.assertTrue((mask == 1).all().item())

    def test_contiguous_outputs(self) -> None:
        image, mask = self.transform(self.image, self.mask)

        self.assertTrue(image.is_contiguous())
        self.assertTrue(mask.is_contiguous())

    def test_finite_outputs(self) -> None:
        image, mask = self.transform(self.image, self.mask)

        self.assertTrue(torch.isfinite(image).all().item())
        self.assertTrue(torch.isfinite(mask).all().item())

    def test_rgb_channel_order(self) -> None:
        image = np.zeros_like(self.image)
        image[:, :, 0] = 255

        actual, _ = self.transform(image, self.mask)

        self.assertTrue((actual[0] == 1).all().item())
        self.assertTrue((actual[1:] == 0).all().item())

    def test_evaluation_determinism(self) -> None:
        first_image, first_mask = self.transform(self.image, self.mask)
        second_image, second_mask = self.transform(self.image, self.mask)

        torch.testing.assert_close(first_image, second_image)
        torch.testing.assert_close(first_mask, second_mask)

    def test_horizontal_flip(self) -> None:
        transform = SegmentationTransform(
            image_size=(8, 12),
            training=True,
            horizontal_flip_probability=1.0,
            vertical_flip_probability=0.0,
            brightness_limit=0.0,
            contrast_limit=0.0,
        )

        original_image, original_mask = self.transform(self.image, self.mask)
        image, mask = transform(self.image, self.mask)

        torch.testing.assert_close(image, torch.flip(original_image, dims=[2]))
        torch.testing.assert_close(mask, torch.flip(original_mask, dims=[2]))

    def test_vertical_flip(self) -> None:
        transform = SegmentationTransform(
            image_size=(8, 12),
            training=True,
            horizontal_flip_probability=0.0,
            vertical_flip_probability=1.0,
            brightness_limit=0.0,
            contrast_limit=0.0,
        )

        original_image, original_mask = self.transform(self.image, self.mask)
        image, mask = transform(self.image, self.mask)

        torch.testing.assert_close(image, torch.flip(original_image, dims=[1]))
        torch.testing.assert_close(mask, torch.flip(original_mask, dims=[1]))

    def test_combined_flips(self) -> None:
        transform = SegmentationTransform(
            image_size=(8, 12),
            training=True,
            horizontal_flip_probability=1.0,
            vertical_flip_probability=1.0,
            brightness_limit=0.0,
            contrast_limit=0.0,
        )

        original_image, original_mask = self.transform(self.image, self.mask)
        image, mask = transform(self.image, self.mask)

        torch.testing.assert_close(image, torch.flip(original_image, dims=[1, 2]))
        torch.testing.assert_close(mask, torch.flip(original_mask, dims=[1, 2]))

    def test_geometric_alignment(self) -> None:
        transform = SegmentationTransform(
            image_size=(8, 12),
            training=True,
            brightness_limit=0.0,
            contrast_limit=0.0,
        )

        for seed in range(10):
            with self.subTest(seed=seed):
                random.seed(seed)
                image, mask = transform(self.image, self.mask)

                torch.testing.assert_close(image[0], mask[0])

    def test_photometry_does_not_modify_mask(self) -> None:
        transform = SegmentationTransform(
            image_size=(8, 12),
            training=True,
            horizontal_flip_probability=0.0,
            vertical_flip_probability=0.0,
        )

        original_image, original_mask = self.transform(self.image, self.mask)

        with patch("src.datasets.transforms.random.uniform", side_effect=[0.15, 1.0]):
            image, mask = transform(self.image, self.mask)

        torch.testing.assert_close(mask, original_mask)
        self.assertFalse(torch.equal(image, original_image))

    def test_photometric_clipping(self) -> None:
        transform = SegmentationTransform(
            image_size=(8, 12),
            training=True,
            horizontal_flip_probability=0.0,
            vertical_flip_probability=0.0,
            brightness_limit=1.0,
            contrast_limit=1.0,
        )

        with patch("src.datasets.transforms.random.uniform", side_effect=[1.0, 2.0]):
            image, _ = transform(self.image, self.mask)

        self.assertGreaterEqual(image.min().item(), 0.0)
        self.assertLessEqual(image.max().item(), 1.0)

    def test_training_seed_reproducibility(self) -> None:
        transform = SegmentationTransform(image_size=(8, 12), training=True)

        random.seed(42)
        first_image, first_mask = transform(self.image, self.mask)

        random.seed(42)
        second_image, second_mask = transform(self.image, self.mask)

        torch.testing.assert_close(first_image, second_image)
        torch.testing.assert_close(first_mask, second_mask)

    def test_inputs_are_not_modified(self) -> None:
        image_copy = self.image.copy()
        mask_copy = self.mask.copy()

        transform = SegmentationTransform(training=True)
        transform(self.image, self.mask)

        np.testing.assert_array_equal(self.image, image_copy)
        np.testing.assert_array_equal(self.mask, mask_copy)

    def test_invalid_image_size(self) -> None:
        for size in [(0, 32), (-1, 32), (32,), (32, 32, 32), (True, 32), (32.5, 32), None]:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    SegmentationTransform(image_size=size)

    def test_invalid_augmentation_parameters(self) -> None:
        names = [
            "horizontal_flip_probability",
            "vertical_flip_probability",
            "brightness_limit",
            "contrast_limit",
        ]

        for name in names:
            for value in [-0.1, 1.1, float("nan"), float("inf"), True, "invalid"]:
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        SegmentationTransform(**{name: value})

    def test_invalid_training_type(self) -> None:
        with self.assertRaises(TypeError):
            SegmentationTransform(training="train")

    def test_invalid_image_shape(self) -> None:
        for shape in [(8, 12), (8, 12, 1), (8, 12, 4)]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    self.transform(np.zeros(shape, dtype=np.uint8), self.mask)

    def test_invalid_mask_shape(self) -> None:
        with self.assertRaises(ValueError):
            self.transform(self.image, self.mask[:, :, None])

    def test_mismatched_spatial_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            self.transform(self.image, np.zeros((4, 6), dtype=np.uint8))

    def test_invalid_input_dtypes(self) -> None:
        with self.assertRaises(TypeError):
            self.transform(self.image.astype(np.float32), self.mask)

        with self.assertRaises(TypeError):
            self.transform(self.image, self.mask.astype(np.float32))

    def test_non_array_inputs(self) -> None:
        with self.assertRaises(TypeError):
            self.transform(self.image.tolist(), self.mask)

    def test_empty_inputs(self) -> None:
        image = np.zeros((0, 12, 3), dtype=np.uint8)
        mask = np.zeros((0, 12), dtype=np.uint8)

        with self.assertRaises(ValueError):
            self.transform(image, mask)


if __name__ == "__main__":
    unittest.main()
