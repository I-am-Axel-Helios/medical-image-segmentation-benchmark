import unittest

import numpy as np

from src.evaluation.metrics import compute_confusion_counts
from src.utils.visualization import (
    TRUE_NEGATIVE_COLOR,
    TRUE_POSITIVE_COLOR,
    FALSE_POSITIVE_COLOR,
    FALSE_NEGATIVE_COLOR,
    create_error_map,
)


class TestCreateErrorMap(unittest.TestCase):
    """Test the construction of RGB segmentation error maps."""

    def setUp(self):
        """Create reference binary masks for the tests."""
        self.prediction = np.array([[0, 1, 1], [0, 1, 1], [0, 0, 0]], dtype=np.uint8)
        self.target = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0]], dtype=np.uint8)

    def test_output_shape(self):
        """Verify that the error map has three RGB channels."""
        error_map = create_error_map(self.prediction, self.target)

        self.assertEqual(error_map.shape, (3, 3, 3))

    def test_output_dtype(self):
        """Verify that the error map uses uint8 values."""
        error_map = create_error_map(self.prediction, self.target)

        self.assertEqual(error_map.dtype, np.uint8)

    def test_exact_error_map(self):
        """Verify the exact RGB value of every output pixel."""
        expected = np.array([
            [[0, 0, 0], [59, 130, 246], [34, 197, 94]],
            [[0, 0, 0], [34, 197, 94], [59, 130, 246]],
            [[0, 0, 0], [239, 68, 68], [0, 0, 0]]
        ], dtype=np.uint8)

        error_map = create_error_map(self.prediction, self.target)

        np.testing.assert_array_equal(error_map, expected)

    def test_color_constants(self):
        """Verify that the RGB color convention is preserved."""
        self.assertEqual(TRUE_NEGATIVE_COLOR, (0, 0, 0))
        self.assertEqual(TRUE_POSITIVE_COLOR, (34, 197, 94))
        self.assertEqual(FALSE_POSITIVE_COLOR, (59, 130, 246))
        self.assertEqual(FALSE_NEGATIVE_COLOR, (239, 68, 68))

    def test_all_true_negatives(self):
        """Verify the error map when all pixels are true negatives."""
        prediction = np.zeros((3, 4), dtype=np.uint8)
        target = np.zeros((3, 4), dtype=np.uint8)

        error_map = create_error_map(prediction, target)
        expected = np.full((3, 4, 3), TRUE_NEGATIVE_COLOR, dtype=np.uint8)

        np.testing.assert_array_equal(error_map, expected)

    def test_all_true_positives(self):
        """Verify the error map when all pixels are true positives."""
        prediction = np.ones((3, 4), dtype=np.uint8)
        target = np.ones((3, 4), dtype=np.uint8)

        error_map = create_error_map(prediction, target)
        expected = np.full((3, 4, 3), TRUE_POSITIVE_COLOR, dtype=np.uint8)

        np.testing.assert_array_equal(error_map, expected)

    def test_all_false_positives(self):
        """Verify the error map when all pixels are false positives."""
        prediction = np.ones((3, 4), dtype=np.uint8)
        target = np.zeros((3, 4), dtype=np.uint8)

        error_map = create_error_map(prediction, target)
        expected = np.full((3, 4, 3), FALSE_POSITIVE_COLOR, dtype=np.uint8)

        np.testing.assert_array_equal(error_map, expected)

    def test_all_false_negatives(self):
        """Verify the error map when all pixels are false negatives."""
        prediction = np.zeros((3, 4), dtype=np.uint8)
        target = np.ones((3, 4), dtype=np.uint8)

        error_map = create_error_map(prediction, target)
        expected = np.full((3, 4, 3), FALSE_NEGATIVE_COLOR, dtype=np.uint8)

        np.testing.assert_array_equal(error_map, expected)

    def test_perfect_prediction(self):
        """Verify that a perfect prediction contains only TP and TN colors."""
        prediction = self.target.copy()

        error_map = create_error_map(prediction, self.target)

        self.assertTrue(np.all(error_map[self.target == 0] == TRUE_NEGATIVE_COLOR))
        self.assertTrue(np.all(error_map[self.target == 1] == TRUE_POSITIVE_COLOR))

    def test_completely_inverted_prediction(self):
        """Verify that an inverted prediction contains only FP and FN colors."""
        prediction = 1 - self.target

        error_map = create_error_map(prediction, self.target)

        self.assertTrue(np.all(error_map[self.target == 0] == FALSE_POSITIVE_COLOR))
        self.assertTrue(np.all(error_map[self.target == 1] == FALSE_NEGATIVE_COLOR))

    def test_single_pixel_masks(self):
        """Verify error map construction for every single-pixel combination."""
        cases = [
            (0, 0, TRUE_NEGATIVE_COLOR),
            (1, 1, TRUE_POSITIVE_COLOR),
            (1, 0, FALSE_POSITIVE_COLOR),
            (0, 1, FALSE_NEGATIVE_COLOR),
        ]

        for predicted_value, target_value, expected_color in cases:
            with self.subTest(prediction=predicted_value, target=target_value):
                prediction = np.array([[predicted_value]], dtype=np.uint8)
                target = np.array([[target_value]], dtype=np.uint8)

                error_map = create_error_map(prediction, target)
                expected = np.array([[expected_color]], dtype=np.uint8)

                np.testing.assert_array_equal(error_map, expected)

    def test_boolean_masks(self):
        """Verify compatibility with boolean segmentation masks."""
        prediction = self.prediction.astype(np.bool_)
        target = self.target.astype(np.bool_)

        error_map = create_error_map(prediction, target)
        expected = create_error_map(self.prediction, self.target)

        np.testing.assert_array_equal(error_map, expected)

    def test_signed_integer_masks(self):
        """Verify compatibility with signed integer masks."""
        expected = create_error_map(self.prediction, self.target)

        for dtype in (np.int8, np.int16, np.int32, np.int64):
            with self.subTest(dtype=dtype):
                prediction = self.prediction.astype(dtype)
                target = self.target.astype(dtype)

                error_map = create_error_map(prediction, target)

                np.testing.assert_array_equal(error_map, expected)

    def test_unsigned_integer_masks(self):
        """Verify compatibility with unsigned integer masks."""
        expected = create_error_map(self.prediction, self.target)

        for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
            with self.subTest(dtype=dtype):
                prediction = self.prediction.astype(dtype)
                target = self.target.astype(dtype)

                error_map = create_error_map(prediction, target)

                np.testing.assert_array_equal(error_map, expected)

    def test_floating_point_masks(self):
        """Verify compatibility with binary floating-point masks."""
        expected = create_error_map(self.prediction, self.target)

        for dtype in (np.float16, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                prediction = self.prediction.astype(dtype)
                target = self.target.astype(dtype)

                error_map = create_error_map(prediction, target)

                np.testing.assert_array_equal(error_map, expected)

    def test_mixed_input_dtypes(self):
        """Verify compatibility with masks having different data types."""
        prediction = self.prediction.astype(np.float32)
        target = self.target.astype(np.bool_)

        error_map = create_error_map(prediction, target)
        expected = create_error_map(self.prediction, self.target)

        np.testing.assert_array_equal(error_map, expected)

    def test_output_dtype_independence(self):
        """Verify that the output dtype is independent of input dtypes."""
        dtypes = (np.bool_, np.uint8, np.int32, np.int64, np.float32, np.float64)

        for prediction_dtype in dtypes:
            for target_dtype in dtypes:
                with self.subTest(prediction_dtype=prediction_dtype, target_dtype=target_dtype):
                    prediction = self.prediction.astype(prediction_dtype)
                    target = self.target.astype(target_dtype)

                    error_map = create_error_map(prediction, target)

                    self.assertEqual(error_map.dtype, np.dtype(np.uint8))

    def test_one_dimensional_prediction(self):
        """Verify that a one-dimensional prediction is rejected."""
        prediction = self.prediction.flatten()

        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            create_error_map(prediction, self.target)

    def test_one_dimensional_target(self):
        """Verify that a one-dimensional target is rejected."""
        target = self.target.flatten()

        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            create_error_map(self.prediction, target)

    def test_three_dimensional_prediction(self):
        """Verify that a three-dimensional prediction is rejected."""
        prediction = np.expand_dims(self.prediction, axis=-1)

        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            create_error_map(prediction, self.target)

    def test_three_dimensional_target(self):
        """Verify that a three-dimensional target is rejected."""
        target = np.expand_dims(self.target, axis=-1)

        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            create_error_map(self.prediction, target)

    def test_mismatched_shapes(self):
        """Verify that masks with different spatial dimensions are rejected."""
        prediction = np.zeros((2, 3), dtype=np.uint8)
        target = np.zeros((3, 2), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "same shape"):
            create_error_map(prediction, target)

    def test_empty_masks(self):
        """Verify that empty two-dimensional masks are rejected."""
        for shape in ((0, 0), (0, 3), (3, 0)):
            with self.subTest(shape=shape):
                prediction = np.zeros(shape, dtype=np.uint8)
                target = np.zeros(shape, dtype=np.uint8)

                with self.assertRaisesRegex(ValueError, "must not be empty"):
                    create_error_map(prediction, target)

    def test_non_binary_prediction(self):
        """Verify that non-binary prediction values are rejected."""
        for value in (-1, 2, 255):
            with self.subTest(value=value):
                prediction = self.prediction.astype(np.int32)
                prediction[0, 0] = value

                with self.assertRaisesRegex(ValueError, "Prediction must contain only binary values"):
                    create_error_map(prediction, self.target)

    def test_non_binary_target(self):
        """Verify that non-binary target values are rejected."""
        for value in (-1, 2, 255):
            with self.subTest(value=value):
                target = self.target.astype(np.int32)
                target[0, 0] = value

                with self.assertRaisesRegex(ValueError, "Target must contain only binary values"):
                    create_error_map(self.prediction, target)

    def test_probability_prediction(self):
        """Verify that non-thresholded predictions are rejected."""
        prediction = self.prediction.astype(np.float32)
        prediction[0, 0] = 0.75

        with self.assertRaisesRegex(ValueError, "Prediction must contain only binary values"):
            create_error_map(prediction, self.target)

    def test_probability_target(self):
        """Verify that non-binary soft targets are rejected."""
        target = self.target.astype(np.float32)
        target[0, 0] = 0.25

        with self.assertRaisesRegex(ValueError, "Target must contain only binary values"):
            create_error_map(self.prediction, target)

    def test_non_finite_prediction(self):
        """Verify that NaN and infinite prediction values are rejected."""
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                prediction = self.prediction.astype(np.float64)
                prediction[0, 0] = value

                with self.assertRaisesRegex(ValueError, "Prediction must contain only binary values"):
                    create_error_map(prediction, self.target)

    def test_non_finite_target(self):
        """Verify that NaN and infinite target values are rejected."""
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                target = self.target.astype(np.float64)
                target[0, 0] = value

                with self.assertRaisesRegex(ValueError, "Target must contain only binary values"):
                    create_error_map(self.prediction, target)

    def test_prediction_not_modified(self):
        """Verify that the input prediction is not modified."""
        original_prediction = self.prediction.copy()

        create_error_map(self.prediction, self.target)

        np.testing.assert_array_equal(self.prediction, original_prediction)

    def test_target_not_modified(self):
        """Verify that the input target is not modified."""
        original_target = self.target.copy()

        create_error_map(self.prediction, self.target)

        np.testing.assert_array_equal(self.target, original_target)

    def test_deterministic_output(self):
        """Verify that identical inputs produce identical error maps."""
        first_error_map = create_error_map(self.prediction, self.target)
        second_error_map = create_error_map(self.prediction, self.target)

        np.testing.assert_array_equal(first_error_map, second_error_map)

    def test_independent_output_arrays(self):
        """Verify that successive calls return independent arrays."""
        first_error_map = create_error_map(self.prediction, self.target)
        second_error_map = create_error_map(self.prediction, self.target)

        self.assertFalse(np.shares_memory(first_error_map, second_error_map))

    def test_non_contiguous_masks(self):
        """Verify compatibility with non-contiguous NumPy arrays."""
        prediction = self.prediction.T
        target = self.target.T

        error_map = create_error_map(prediction, target)
        expected = create_error_map(self.prediction, self.target).transpose(1, 0, 2)

        np.testing.assert_array_equal(error_map, expected)

    def test_all_pixels_have_valid_colors(self):
        """Verify that every output pixel has an authorized RGB color."""
        error_map = create_error_map(self.prediction, self.target)

        valid_colors = np.array([
            TRUE_NEGATIVE_COLOR,
            TRUE_POSITIVE_COLOR,
            FALSE_POSITIVE_COLOR,
            FALSE_NEGATIVE_COLOR,
        ], dtype=np.uint8)

        pixels = error_map.reshape(-1, 3)
        color_matches = np.all(pixels[:, None, :] == valid_colors[None, :, :], axis=-1)

        self.assertTrue(color_matches.any(axis=1).all())

    def test_confusion_counts_consistency(self):
        """Verify consistency between error map colors and confusion counts."""
        error_map = create_error_map(self.prediction, self.target)
        counts = compute_confusion_counts(self.prediction, self.target)

        color_mapping = {
            "tn": TRUE_NEGATIVE_COLOR,
            "tp": TRUE_POSITIVE_COLOR,
            "fp": FALSE_POSITIVE_COLOR,
            "fn": FALSE_NEGATIVE_COLOR,
        }

        for count_name, color in color_mapping.items():
            with self.subTest(count_name=count_name):
                color_count = np.count_nonzero(np.all(error_map == color, axis=-1))

                self.assertEqual(color_count, counts[count_name])

    def test_random_masks_confusion_consistency(self):
        """Verify confusion count consistency across random binary masks."""
        rng = np.random.default_rng(42)

        color_mapping = {
            "tn": TRUE_NEGATIVE_COLOR,
            "tp": TRUE_POSITIVE_COLOR,
            "fp": FALSE_POSITIVE_COLOR,
            "fn": FALSE_NEGATIVE_COLOR,
        }

        for shape in ((1, 1), (3, 5), (32, 48), (128, 128), (256, 256)):
            with self.subTest(shape=shape):
                prediction = rng.integers(0, 2, size=shape, dtype=np.uint8)
                target = rng.integers(0, 2, size=shape, dtype=np.uint8)

                error_map = create_error_map(prediction, target)
                counts = compute_confusion_counts(prediction, target)

                for count_name, color in color_mapping.items():
                    color_count = np.count_nonzero(np.all(error_map == color, axis=-1))

                    self.assertEqual(color_count, counts[count_name])

                self.assertEqual(sum(counts.values()), prediction.size)