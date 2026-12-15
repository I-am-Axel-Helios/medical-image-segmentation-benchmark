"""Unit tests for shared image processing utilities."""

import unittest

import cv2
import numpy as np

from src.utils.image_processing import resize_image_and_mask


class TestResizeImageAndMask(unittest.TestCase):
    """Test paired image and mask resizing."""

    def setUp(self) -> None:
        """Create reproducible image and mask fixtures."""
        rng = np.random.default_rng(42)

        self.image = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)

        self.mask = np.zeros((48, 64), dtype=np.uint8)
        self.mask[10:30, 15:40] = 1

    def test_square_output_shape(self):
        image, mask = resize_image_and_mask(self.image, self.mask, (32, 32))

        self.assertEqual(image.shape, (32, 32, 3))
        self.assertEqual(mask.shape, (32, 32))

    def test_rectangular_output_shape(self):
        image, mask = resize_image_and_mask(self.image, self.mask, (24, 40))

        self.assertEqual(image.shape, (24, 40, 3))
        self.assertEqual(mask.shape, (24, 40))

    def test_downsampling(self):
        image, mask = resize_image_and_mask(self.image, self.mask, (12, 16))

        self.assertEqual(image.shape, (12, 16, 3))
        self.assertEqual(mask.shape, (12, 16))

    def test_upsampling(self):
        image, mask = resize_image_and_mask(self.image, self.mask, (96, 128))

        self.assertEqual(image.shape, (96, 128, 3))
        self.assertEqual(mask.shape, (96, 128))

    def test_same_size_preserves_values(self):
        image, mask = resize_image_and_mask(self.image, self.mask, (48, 64))

        np.testing.assert_array_equal(image, self.image)
        np.testing.assert_array_equal(mask, self.mask)

    def test_single_pixel_output(self):
        image, mask = resize_image_and_mask(self.image, self.mask, (1, 1))

        self.assertEqual(image.shape, (1, 1, 3))
        self.assertEqual(mask.shape, (1, 1))

    def test_list_image_size(self):
        image, mask = resize_image_and_mask(self.image, self.mask, [24, 32])

        self.assertEqual(image.shape, (24, 32, 3))
        self.assertEqual(mask.shape, (24, 32))

    def test_image_dtype_preserved(self):
        image, _ = resize_image_and_mask(self.image, self.mask, (32, 32))

        self.assertEqual(image.dtype, np.uint8)

    def test_mask_dtype_preserved(self):
        _, mask = resize_image_and_mask(self.image, self.mask, (32, 32))

        self.assertEqual(mask.dtype, np.uint8)

    def test_binary_mask_values_preserved(self):
        _, mask = resize_image_and_mask(self.image, self.mask, (32, 32))

        self.assertEqual(set(np.unique(mask)), {0, 1})

    def test_grayscale_binary_mask_values_preserved(self):
        grayscale_mask = self.mask * 255

        _, mask = resize_image_and_mask(self.image, grayscale_mask, (32, 32))

        self.assertEqual(set(np.unique(mask)), {0, 255})

    def test_multilevel_grayscale_mask(self):
        grayscale_mask = np.zeros((48, 64), dtype=np.uint8)
        grayscale_mask[8:24, 8:24] = 64
        grayscale_mask[24:40, 24:48] = 128
        grayscale_mask[8:24, 40:56] = 255

        _, mask = resize_image_and_mask(self.image, grayscale_mask, (24, 32))

        self.assertEqual(set(np.unique(mask)), {0, 64, 128, 255})

    def test_empty_foreground_mask(self):
        empty_mask = np.zeros_like(self.mask)

        _, mask = resize_image_and_mask(self.image, empty_mask, (32, 32))

        self.assertTrue(np.all(mask == 0))

    def test_full_foreground_mask(self):
        full_mask = np.ones_like(self.mask)

        _, mask = resize_image_and_mask(self.image, full_mask, (32, 32))

        self.assertTrue(np.all(mask == 1))

    def test_binary_encoding_equivalence(self):
        _, binary_mask = resize_image_and_mask(self.image, self.mask, (32, 40))
        _, grayscale_mask = resize_image_and_mask(self.image, self.mask * 255, (32, 40))

        np.testing.assert_array_equal(binary_mask, grayscale_mask > 127)

    def test_thresholding_and_resizing_equivalence(self):
        rng = np.random.default_rng(42)
        grayscale_mask = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)

        binary_mask = (grayscale_mask > 127).astype(np.uint8)

        _, resized_binary = resize_image_and_mask(self.image, binary_mask, (25, 37))
        _, resized_grayscale = resize_image_and_mask(self.image, grayscale_mask, (25, 37))

        np.testing.assert_array_equal(resized_binary, resized_grayscale > 127)

    def test_image_matches_linear_interpolation(self):
        image, _ = resize_image_and_mask(self.image, self.mask, (24, 40))

        expected = cv2.resize(self.image, (40, 24), interpolation=cv2.INTER_LINEAR)

        np.testing.assert_array_equal(image, expected)

    def test_mask_matches_nearest_interpolation(self):
        _, mask = resize_image_and_mask(self.image, self.mask, (24, 40))

        expected = cv2.resize(self.mask, (40, 24), interpolation=cv2.INTER_NEAREST)

        np.testing.assert_array_equal(mask, expected)

    def test_inputs_are_not_modified(self):
        original_image = self.image.copy()
        original_mask = self.mask.copy()

        resize_image_and_mask(self.image, self.mask, (32, 32))

        np.testing.assert_array_equal(self.image, original_image)
        np.testing.assert_array_equal(self.mask, original_mask)

    def test_deterministic_output(self):
        image_a, mask_a = resize_image_and_mask(self.image, self.mask, (32, 32))
        image_b, mask_b = resize_image_and_mask(self.image, self.mask, (32, 32))

        np.testing.assert_array_equal(image_a, image_b)
        np.testing.assert_array_equal(mask_a, mask_b)

    def test_invalid_image_type(self):
        with self.assertRaises(TypeError):
            resize_image_and_mask(self.image.tolist(), self.mask, (32, 32))

    def test_invalid_mask_type(self):
        with self.assertRaises(TypeError):
            resize_image_and_mask(self.image, self.mask.tolist(), (32, 32))

    def test_invalid_image_shape(self):
        invalid_images = [
            np.zeros((48, 64), dtype=np.uint8),
            np.zeros((48, 64, 1), dtype=np.uint8),
            np.zeros((48, 64, 4), dtype=np.uint8),
            np.zeros((1, 48, 64, 3), dtype=np.uint8),
        ]

        for image in invalid_images:
            with self.subTest(shape=image.shape):
                with self.assertRaises(ValueError):
                    resize_image_and_mask(image, self.mask, (32, 32))

    def test_invalid_mask_shape(self):
        invalid_masks = [
            np.zeros((48, 64, 1), dtype=np.uint8),
            np.zeros((48, 64, 3), dtype=np.uint8),
            np.zeros(48, dtype=np.uint8),
        ]

        for mask in invalid_masks:
            with self.subTest(shape=mask.shape):
                with self.assertRaises(ValueError):
                    resize_image_and_mask(self.image, mask, (32, 32))

    def test_mismatched_spatial_dimensions(self):
        mask = np.zeros((32, 32), dtype=np.uint8)

        with self.assertRaises(ValueError):
            resize_image_and_mask(self.image, mask, (32, 32))

    def test_empty_arrays(self):
        image = np.zeros((0, 64, 3), dtype=np.uint8)
        mask = np.zeros((0, 64), dtype=np.uint8)

        with self.assertRaises(ValueError):
            resize_image_and_mask(image, mask, (32, 32))

    def test_invalid_image_dtype(self):
        for dtype in [np.float32, np.float64, np.int32, np.uint16, np.bool_]:
            with self.subTest(dtype=dtype):
                with self.assertRaises(TypeError):
                    resize_image_and_mask(self.image.astype(dtype), self.mask, (32, 32))

    def test_invalid_mask_dtype(self):
        for dtype in [np.float32, np.float64, np.int32, np.uint16, np.bool_]:
            with self.subTest(dtype=dtype):
                with self.assertRaises(TypeError):
                    resize_image_and_mask(self.image, self.mask.astype(dtype), (32, 32))

    def test_invalid_image_size_structure(self):
        invalid_sizes = [None, 32, "32", (), (32,), (32, 32, 32)]

        for size in invalid_sizes:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    resize_image_and_mask(self.image, self.mask, size)

    def test_invalid_image_size_values(self):
        invalid_sizes = [
            (0, 32),
            (32, 0),
            (-1, 32),
            (32, -1),
            (32.5, 32),
            (32, 32.5),
            (True, 32),
            (32, False),
            ("32", 32),
            (32, None),
        ]

        for size in invalid_sizes:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    resize_image_and_mask(self.image, self.mask, size)


if __name__ == "__main__":
    unittest.main()