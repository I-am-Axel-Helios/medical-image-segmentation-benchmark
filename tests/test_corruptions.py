
"""Tests for reproducible image corruption functions."""

import unittest

import numpy as np

from src.evaluation.corruptions import (
    CORRUPTION_LEVELS,
    apply_corruption,
    derive_image_seed,
    gaussian_blur,
    gaussian_noise,
    reduce_brightness,
    reduce_contrast,
    to_uint8,
    validate_image,
)


class TestCorruptions(unittest.TestCase):
    """Validate corruption behavior and reproducibility."""

    def setUp(self):
        generator = np.random.default_rng(42)
        self.image = generator.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    def test_valid_image(self):
        validate_image(self.image)

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            validate_image([[0, 1]])

    def test_invalid_dtype(self):
        with self.assertRaises(TypeError):
            validate_image(self.image.astype(np.float32))

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            validate_image(self.image[:, :, 0])

    def test_invalid_channels(self):
        with self.assertRaises(ValueError):
            validate_image(self.image[:, :, :2])

    def test_empty_image(self):
        with self.assertRaises(ValueError):
            validate_image(np.empty((0, 64, 3), dtype=np.uint8))

    def test_number_of_conditions(self):
        self.assertEqual(len(CORRUPTION_LEVELS), 4)
        self.assertEqual(sum(map(len, CORRUPTION_LEVELS.values())), 12)

    def test_uint8_conversion(self):
        values = np.array([-0.5, 0.0, 0.5, 1.0, 1.5])
        expected = np.array([0, 0, 128, 255, 255], dtype=np.uint8)

        np.testing.assert_array_equal(to_uint8(values), expected)

    def test_seed_reproducibility(self):
        first = derive_image_seed("image_1", "gaussian_noise", "mild")
        second = derive_image_seed("image_1", "gaussian_noise", "mild")

        self.assertEqual(first, second)

    def test_seed_changes_with_image_id(self):
        first = derive_image_seed("image_1", "gaussian_noise", "mild")
        second = derive_image_seed("image_2", "gaussian_noise", "mild")

        self.assertNotEqual(first, second)

    def test_seed_changes_with_severity(self):
        first = derive_image_seed("image_1", "gaussian_noise", "mild")
        second = derive_image_seed("image_1", "gaussian_noise", "severe")

        self.assertNotEqual(first, second)

    def test_seed_changes_with_global_seed(self):
        first = derive_image_seed("image_1", "gaussian_noise", "mild", 42)
        second = derive_image_seed("image_1", "gaussian_noise", "mild", 43)

        self.assertNotEqual(first, second)

    def test_noise_reproducibility(self):
        first = gaussian_noise(self.image, 0.05, seed=42)
        second = gaussian_noise(self.image, 0.05, seed=42)

        np.testing.assert_array_equal(first, second)

    def test_noise_different_seeds(self):
        first = gaussian_noise(self.image, 0.05, seed=42)
        second = gaussian_noise(self.image, 0.05, seed=43)

        self.assertFalse(np.array_equal(first, second))

    def test_zero_noise(self):
        result = gaussian_noise(self.image, 0.0)

        np.testing.assert_array_equal(result, self.image)

    def test_noise_strength(self):
        image = np.full((128, 128, 3), 128, dtype=np.uint8)

        mild = gaussian_noise(image, 0.02)
        severe = gaussian_noise(image, 0.10)

        self.assertGreater(severe.std(), mild.std())

    def test_blur_constant_image(self):
        image = np.full((64, 64, 3), 128, dtype=np.uint8)
        result = gaussian_blur(image, 3.0)

        np.testing.assert_array_equal(result, image)

    def test_blur_reduces_variation(self):
        mild = gaussian_blur(self.image, 0.5)
        severe = gaussian_blur(self.image, 3.0)

        self.assertLess(severe.std(), mild.std())
        self.assertLess(mild.std(), self.image.std())

    def test_brightness_identity(self):
        result = reduce_brightness(self.image, 1.0)

        np.testing.assert_array_equal(result, self.image)

    def test_brightness_zero(self):
        result = reduce_brightness(self.image, 0.0)

        self.assertEqual(result.max(), 0)

    def test_brightness_reduction(self):
        mild = reduce_brightness(self.image, 0.85)
        severe = reduce_brightness(self.image, 0.45)

        self.assertLess(severe.mean(), mild.mean())
        self.assertLess(mild.mean(), self.image.mean())

    def test_contrast_identity(self):
        result = reduce_contrast(self.image, 1.0)

        np.testing.assert_array_equal(result, self.image)

    def test_contrast_zero(self):
        result = reduce_contrast(self.image, 0.0)

        self.assertEqual(np.unique(result).size, 1)

    def test_contrast_reduction(self):
        mild = reduce_contrast(self.image, 0.85)
        severe = reduce_contrast(self.image, 0.45)

        self.assertLess(severe.std(), mild.std())
        self.assertLess(mild.std(), self.image.std())

    def test_contrast_mean_preservation(self):
        result = reduce_contrast(self.image, 0.45)

        self.assertAlmostEqual(result.mean(), self.image.mean(), delta=0.5)

    def test_invalid_noise_sigma(self):
        for sigma in [-1.0, np.nan, np.inf]:
            with self.subTest(sigma=sigma):
                with self.assertRaises(ValueError):
                    gaussian_noise(self.image, sigma)

    def test_invalid_blur_sigma(self):
        for sigma in [-1.0, 0.0, np.nan, np.inf]:
            with self.subTest(sigma=sigma):
                with self.assertRaises(ValueError):
                    gaussian_blur(self.image, sigma)

    def test_invalid_brightness_factor(self):
        for factor in [-0.1, 1.1, np.nan, np.inf]:
            with self.subTest(factor=factor):
                with self.assertRaises(ValueError):
                    reduce_brightness(self.image, factor)

    def test_invalid_contrast_factor(self):
        for factor in [-0.1, 1.1, np.nan, np.inf]:
            with self.subTest(factor=factor):
                with self.assertRaises(ValueError):
                    reduce_contrast(self.image, factor)

    def test_unsupported_corruption(self):
        with self.assertRaises(ValueError):
            apply_corruption(self.image, "unknown", "mild", "image_1")

    def test_unsupported_severity(self):
        with self.assertRaises(ValueError):
            apply_corruption(self.image, "gaussian_noise", "unknown", "image_1")

    def test_all_conditions(self):
        for corruption, levels in CORRUPTION_LEVELS.items():
            for severity in levels:
                with self.subTest(corruption=corruption, severity=severity):
                    result = apply_corruption(self.image, corruption, severity, "image_1")

                    self.assertEqual(result.shape, self.image.shape)
                    self.assertEqual(result.dtype, np.uint8)
                    self.assertGreaterEqual(result.min(), 0)
                    self.assertLessEqual(result.max(), 255)
                    self.assertFalse(np.array_equal(result, self.image))

    def test_input_not_modified(self):
        original = self.image.copy()

        for corruption, levels in CORRUPTION_LEVELS.items():
            for severity in levels:
                apply_corruption(self.image, corruption, severity, "image_1")

        np.testing.assert_array_equal(self.image, original)

    def test_all_conditions_reproducible(self):
        for corruption, levels in CORRUPTION_LEVELS.items():
            for severity in levels:
                with self.subTest(corruption=corruption, severity=severity):
                    first = apply_corruption(self.image, corruption, severity, "image_1")
                    second = apply_corruption(self.image, corruption, severity, "image_1")

                    np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
