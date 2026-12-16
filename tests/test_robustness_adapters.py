
"""Tests for robustness dataset and prediction adapters."""

import unittest

import numpy as np
import torch

from src.evaluation.robustness_dataset import (
    tensor_to_binary_mask,
    tensor_to_rgb,
)
from src.evaluation.robustness_predictors import (
    SUPPORTED_METHODS,
    create_baseline_predictor,
    create_predictor,
    image_to_tensor,
    validate_rgb_image,
)


class TestRobustnessAdapters(unittest.TestCase):
    """Validate image conversions and prediction interfaces."""

    def setUp(self):
        generator = np.random.default_rng(42)

        self.image = generator.integers(
            0, 256, size=(64, 64, 3), dtype=np.uint8
        )

    def test_supported_methods(self):
        self.assertEqual(len(SUPPORTED_METHODS), 5)

    def test_valid_rgb_image(self):
        validate_rgb_image(self.image)

    def test_invalid_rgb_type(self):
        with self.assertRaises(TypeError):
            validate_rgb_image(self.image.tolist())

    def test_invalid_rgb_dimensions(self):
        with self.assertRaises(ValueError):
            validate_rgb_image(self.image[:, :, 0])

    def test_invalid_rgb_dtype(self):
        with self.assertRaises(TypeError):
            validate_rgb_image(self.image.astype(np.float32))

    def test_empty_rgb_image(self):
        image = np.empty((0, 0, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            validate_rgb_image(image)

    def test_image_tensor_shape(self):
        tensor = image_to_tensor(self.image)

        self.assertEqual(tuple(tensor.shape), (1, 3, 64, 64))

    def test_image_tensor_dtype(self):
        tensor = image_to_tensor(self.image)

        self.assertEqual(tensor.dtype, torch.float32)

    def test_image_tensor_range(self):
        tensor = image_to_tensor(self.image)

        self.assertGreaterEqual(tensor.min().item(), 0.0)
        self.assertLessEqual(tensor.max().item(), 1.0)

    def test_exact_rgb_round_trip(self):
        tensor = image_to_tensor(self.image)
        reconstructed = tensor_to_rgb(tensor[0])

        np.testing.assert_array_equal(reconstructed, self.image)

    def test_all_uint8_values_round_trip(self):
        values = np.arange(256, dtype=np.uint8)
        image = np.repeat(values.reshape(16, 16, 1), 3, axis=2)

        reconstructed = tensor_to_rgb(image_to_tensor(image)[0])

        np.testing.assert_array_equal(reconstructed, image)

    def test_rgb_invalid_tensor_shape(self):
        with self.assertRaises(ValueError):
            tensor_to_rgb(torch.zeros(1, 64, 64))

    def test_rgb_non_finite_tensor(self):
        tensor = torch.zeros(3, 64, 64)
        tensor[0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            tensor_to_rgb(tensor)

    def test_rgb_out_of_range_tensor(self):
        tensor = torch.full((3, 64, 64), 1.5)

        with self.assertRaises(ValueError):
            tensor_to_rgb(tensor)

    def test_binary_mask_conversion(self):
        mask = torch.zeros(1, 64, 64)
        mask[:, 16:32, 16:32] = 1

        result = tensor_to_binary_mask(mask)

        self.assertEqual(result.shape, (64, 64))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.sum(), 256)

    def test_invalid_mask_shape(self):
        with self.assertRaises(ValueError):
            tensor_to_binary_mask(torch.zeros(3, 64, 64))

    def test_non_binary_mask(self):
        with self.assertRaises(ValueError):
            tensor_to_binary_mask(torch.full((1, 64, 64), 0.5))

    def test_otsu_prediction(self):
        predictor = create_baseline_predictor("Otsu")
        prediction = predictor(self.image)

        self.assertEqual(prediction.shape, (64, 64))
        self.assertEqual(prediction.dtype, np.uint8)
        self.assertTrue(np.isin(prediction, [0, 1]).all())

    def test_kmeans_prediction(self):
        predictor = create_baseline_predictor("K-means")
        prediction = predictor(self.image)

        self.assertEqual(prediction.shape, (64, 64))
        self.assertEqual(prediction.dtype, np.uint8)
        self.assertTrue(np.isin(prediction, [0, 1]).all())

    def test_kmeans_reproducibility(self):
        predictor = create_baseline_predictor("K-means", seed=42)

        first = predictor(self.image)
        second = predictor(self.image)

        np.testing.assert_array_equal(first, second)

    def test_predictor_preserves_input(self):
        image = self.image.copy()

        for model_name in ["Otsu", "K-means"]:
            predictor = create_baseline_predictor(model_name)
            predictor(image)

            np.testing.assert_array_equal(image, self.image)

    def test_unknown_baseline(self):
        with self.assertRaises(ValueError):
            create_baseline_predictor("unknown")

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            create_predictor("unknown")

    def test_baseline_factory(self):
        predictor = create_predictor("Otsu")

        self.assertTrue(callable(predictor))
        self.assertEqual(predictor(self.image).shape, (64, 64))


if __name__ == "__main__":
    unittest.main()
