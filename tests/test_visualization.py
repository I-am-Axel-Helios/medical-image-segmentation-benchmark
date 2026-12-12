import unittest

import numpy as np
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image

from src.evaluation.metrics import compute_confusion_counts
from src.utils.visualization import (
    TRUE_NEGATIVE_COLOR,
    TRUE_POSITIVE_COLOR,
    FALSE_POSITIVE_COLOR,
    FALSE_NEGATIVE_COLOR,
    create_error_map,
    create_error_map_legend,
    create_comparison_figure,
    save_figure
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

class TestCreateErrorMapLegend(unittest.TestCase):
    """Test segmentation error map legend creation."""

    def setUp(self):
        self.handles = create_error_map_legend()

        self.expected_labels = [
            "True negative (TN)",
            "True positive (TP)",
            "False positive (FP)",
            "False negative (FN)",
        ]

        self.expected_colors = [
            TRUE_NEGATIVE_COLOR,
            TRUE_POSITIVE_COLOR,
            FALSE_POSITIVE_COLOR,
            FALSE_NEGATIVE_COLOR,
        ]

    def test_returns_list(self):
        self.assertIsInstance(self.handles, list)

    def test_contains_four_handles(self):
        self.assertEqual(len(self.handles), 4)

    def test_all_handles_are_patches(self):
        for handle in self.handles:
            self.assertIsInstance(handle, Patch)

    def test_expected_labels_and_order(self):
        labels = [handle.get_label() for handle in self.handles]

        self.assertEqual(labels, self.expected_labels)

    def test_labels_are_unique(self):
        labels = [handle.get_label() for handle in self.handles]

        self.assertEqual(len(labels), len(set(labels)))

    def test_expected_facecolors(self):
        for handle, color in zip(self.handles, self.expected_colors):
            expected_color = tuple(channel / 255.0 for channel in color)

            np.testing.assert_allclose(handle.get_facecolor()[:3], expected_color)

    def test_facecolors_are_normalized(self):
        for handle in self.handles:
            color = np.asarray(handle.get_facecolor())

            self.assertTrue(np.all(color >= 0.0))
            self.assertTrue(np.all(color <= 1.0))

    def test_facecolors_are_opaque(self):
        for handle in self.handles:
            self.assertAlmostEqual(handle.get_facecolor()[3], 1.0)

    def test_edgecolors_are_gray(self):
        expected_color = (128 / 255.0, 128 / 255.0, 128 / 255.0, 1.0)

        for handle in self.handles:
            np.testing.assert_allclose(handle.get_edgecolor(), expected_color)

    def test_handles_are_distinct_objects(self):
        self.assertEqual(len({id(handle) for handle in self.handles}), 4)

    def test_multiple_calls_return_independent_lists(self):
        other_handles = create_error_map_legend()

        self.assertIsNot(self.handles, other_handles)

    def test_multiple_calls_return_independent_patches(self):
        other_handles = create_error_map_legend()

        for first_handle, second_handle in zip(self.handles, other_handles):
            self.assertIsNot(first_handle, second_handle)

    def test_modifying_handle_does_not_affect_other_calls(self):
        self.handles[0].set_label("Modified label")
        self.handles[0].set_facecolor("white")

        other_handles = create_error_map_legend()

        self.assertEqual(other_handles[0].get_label(), self.expected_labels[0])
        np.testing.assert_allclose(other_handles[0].get_facecolor(), (0.0, 0.0, 0.0, 1.0))

class TestCreateComparisonFigure(unittest.TestCase):
    """Test qualitative segmentation comparison figures."""

    def setUp(self):
        self.image = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)

        self.target = np.array([
            [0, 0, 1],
            [0, 1, 1],
            [0, 1, 0],
        ], dtype=np.uint8)

        self.prediction_a = np.array([
            [0, 1, 1],
            [0, 1, 0],
            [0, 1, 0],
        ], dtype=np.uint8)

        self.prediction_b = np.array([
            [0, 0, 1],
            [1, 1, 1],
            [0, 0, 0],
        ], dtype=np.uint8)

        self.name_a = "Otsu"
        self.name_b = "K-means"
        self.title = "Segmentation comparison"

        self.figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, self.name_a, self.name_b, self.title)

        self.addCleanup(plt.close, self.figure)

    def test_returns_matplotlib_figure(self):
        self.assertIsInstance(self.figure, Figure)

    def test_contains_six_axes(self):
        self.assertEqual(len(self.figure.axes), 6)

    def test_figure_dimensions(self):
        np.testing.assert_allclose(self.figure.get_size_inches(), (15, 10))

    def test_subplot_grid_dimensions(self):
        for axis in self.figure.axes:
            gridspec = axis.get_subplotspec().get_gridspec()

            self.assertEqual(gridspec.nrows, 2)
            self.assertEqual(gridspec.ncols, 3)

    def test_subplot_positions(self):
        for index, axis in enumerate(self.figure.axes):
            subplot_spec = axis.get_subplotspec()

            self.assertEqual(subplot_spec.rowspan.start, index // 3)
            self.assertEqual(subplot_spec.colspan.start, index % 3)
            self.assertEqual(len(subplot_spec.rowspan), 1)
            self.assertEqual(len(subplot_spec.colspan), 1)

    def test_each_axis_contains_one_image(self):
        for axis in self.figure.axes:
            self.assertEqual(len(axis.images), 1)

    def test_axes_are_distinct_objects(self):
        self.assertEqual(len({id(axis) for axis in self.figure.axes}), 6)

    def test_figure_is_open_after_creation(self):
        self.assertTrue(plt.fignum_exists(self.figure.number))

    def test_original_image_title(self):
        self.assertEqual(self.figure.axes[0].get_title(), "Original image")

    def test_ground_truth_title(self):
        self.assertEqual(self.figure.axes[3].get_title(), "Ground truth")

    def test_prediction_a_title(self):
        self.assertEqual(self.figure.axes[1].get_title(), f"{self.name_a} prediction")

    def test_error_map_a_title(self):
        self.assertEqual(self.figure.axes[2].get_title(), f"{self.name_a} error map")

    def test_prediction_b_title(self):
        self.assertEqual(self.figure.axes[4].get_title(), f"{self.name_b} prediction")

    def test_error_map_b_title(self):
        self.assertEqual(self.figure.axes[5].get_title(), f"{self.name_b} error map")

    def test_subplot_titles_order(self):
        expected_titles = [
            "Original image",
            f"{self.name_a} prediction",
            f"{self.name_a} error map",
            "Ground truth",
            f"{self.name_b} prediction",
            f"{self.name_b} error map",
        ]

        actual_titles = [axis.get_title() for axis in self.figure.axes]

        self.assertEqual(actual_titles, expected_titles)

    def test_figure_suptitle(self):
        self.assertEqual(self.figure.get_suptitle(), self.title)

    def test_figure_without_title(self):
        figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, self.name_a, self.name_b)

        self.addCleanup(plt.close, figure)

        self.assertEqual(figure.get_suptitle(), "")

    def test_figure_with_empty_title(self):
        figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, self.name_a, self.name_b, title="")

        self.addCleanup(plt.close, figure)

        self.assertEqual(figure.get_suptitle(), "")

    def test_custom_model_names(self):
        figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "U-Net", "SegFormer")

        self.addCleanup(plt.close, figure)

        self.assertEqual(figure.axes[1].get_title(), "U-Net prediction")
        self.assertEqual(figure.axes[2].get_title(), "U-Net error map")
        self.assertEqual(figure.axes[4].get_title(), "SegFormer prediction")
        self.assertEqual(figure.axes[5].get_title(), "SegFormer error map")

    def test_original_image_content(self):
        displayed_image = self.figure.axes[0].images[0].get_array()

        np.testing.assert_array_equal(displayed_image, self.image)

    def test_ground_truth_content(self):
        displayed_target = self.figure.axes[3].images[0].get_array()

        np.testing.assert_array_equal(displayed_target, self.target)

    def test_prediction_a_content(self):
        displayed_prediction = self.figure.axes[1].images[0].get_array()

        np.testing.assert_array_equal(displayed_prediction, self.prediction_a)

    def test_prediction_b_content(self):
        displayed_prediction = self.figure.axes[4].images[0].get_array()

        np.testing.assert_array_equal(displayed_prediction, self.prediction_b)

    def test_original_image_shape(self):
        displayed_image = self.figure.axes[0].images[0].get_array()

        self.assertEqual(displayed_image.shape, self.image.shape)

    def test_displayed_mask_shapes(self):
        for index in (1, 3, 4):
            displayed_mask = self.figure.axes[index].images[0].get_array()

            self.assertEqual(displayed_mask.shape, self.target.shape)

    def test_original_image_dtype(self):
        displayed_image = self.figure.axes[0].images[0].get_array()

        self.assertEqual(displayed_image.dtype, self.image.dtype)

    def test_displayed_mask_dtypes(self):
        for index in (1, 3, 4):
            displayed_mask = self.figure.axes[index].images[0].get_array()

            self.assertEqual(displayed_mask.dtype, np.uint8)

    def test_displayed_masks_remain_binary(self):
        for index in (1, 3, 4):
            displayed_mask = self.figure.axes[index].images[0].get_array()

            self.assertTrue(np.isin(displayed_mask, [0, 1]).all())

    def test_displayed_predictions_are_distinct(self):
        displayed_prediction_a = self.figure.axes[1].images[0].get_array()
        displayed_prediction_b = self.figure.axes[4].images[0].get_array()

        self.assertFalse(np.array_equal(displayed_prediction_a, displayed_prediction_b))

    def test_error_map_a_content(self):
        displayed_error_map = self.figure.axes[2].images[0].get_array()
        expected_error_map = create_error_map(self.prediction_a, self.target)

        np.testing.assert_array_equal(displayed_error_map, expected_error_map)

    def test_error_map_b_content(self):
        displayed_error_map = self.figure.axes[5].images[0].get_array()
        expected_error_map = create_error_map(self.prediction_b, self.target)

        np.testing.assert_array_equal(displayed_error_map, expected_error_map)

    def test_error_map_shapes(self):
        expected_shape = (*self.target.shape, 3)

        for index in (2, 5):
            displayed_error_map = self.figure.axes[index].images[0].get_array()

            self.assertEqual(displayed_error_map.shape, expected_shape)

    def test_error_map_dtypes(self):
        for index in (2, 5):
            displayed_error_map = self.figure.axes[index].images[0].get_array()

            self.assertEqual(displayed_error_map.dtype, np.uint8)

    def test_error_map_colors_are_valid(self):
        valid_colors = {
            TRUE_NEGATIVE_COLOR,
            TRUE_POSITIVE_COLOR,
            FALSE_POSITIVE_COLOR,
            FALSE_NEGATIVE_COLOR
        }

        for index in (2, 5):
            displayed_error_map = self.figure.axes[index].images[0].get_array()
            unique_colors = np.unique(displayed_error_map.reshape(-1, 3), axis=0)
            observed_colors = {tuple(color) for color in unique_colors}

            self.assertTrue(observed_colors.issubset(valid_colors))

    def test_error_map_a_color_counts(self):
        displayed_error_map = self.figure.axes[2].images[0].get_array()
        expected_counts = compute_confusion_counts(self.prediction_a, self.target)

        color_mapping = {
            "tn": TRUE_NEGATIVE_COLOR,
            "tp": TRUE_POSITIVE_COLOR,
            "fp": FALSE_POSITIVE_COLOR,
            "fn": FALSE_NEGATIVE_COLOR
        }

        for label, color in color_mapping.items():
            observed_count = np.count_nonzero(np.all(displayed_error_map == color, axis=-1))

            self.assertEqual(observed_count, expected_counts[label])

    def test_error_map_b_color_counts(self):
        displayed_error_map = self.figure.axes[5].images[0].get_array()
        expected_counts = compute_confusion_counts(self.prediction_b, self.target)

        color_mapping = {
            "tn": TRUE_NEGATIVE_COLOR,
            "tp": TRUE_POSITIVE_COLOR,
            "fp": FALSE_POSITIVE_COLOR,
            "fn": FALSE_NEGATIVE_COLOR
        }

        for label, color in color_mapping.items():
            observed_count = np.count_nonzero(np.all(displayed_error_map == color, axis=-1))

            self.assertEqual(observed_count, expected_counts[label])

    def test_displayed_error_maps_are_distinct(self):
        displayed_error_map_a = self.figure.axes[2].images[0].get_array()
        displayed_error_map_b = self.figure.axes[5].images[0].get_array()

        self.assertFalse(np.array_equal(displayed_error_map_a, displayed_error_map_b))


    def test_figure_has_one_global_legend(self):
        self.assertEqual(len(self.figure.legends), 1)

    def test_legend_has_four_entries(self):
        legend = self.figure.legends[0]

        self.assertEqual(len(legend.get_texts()), 4)
        self.assertEqual(len(legend.get_patches()), 4)

    def test_legend_labels(self):
        legend = self.figure.legends[0]
        observed_labels = [text.get_text() for text in legend.get_texts()]

        expected_labels = [
            "True negative (TN)",
            "True positive (TP)",
            "False positive (FP)",
            "False negative (FN)"
        ]

        self.assertEqual(observed_labels, expected_labels)

    def test_legend_colors(self):
        legend = self.figure.legends[0]

        expected_colors = [
            TRUE_NEGATIVE_COLOR,
            TRUE_POSITIVE_COLOR,
            FALSE_POSITIVE_COLOR,
            FALSE_NEGATIVE_COLOR
        ]

        for patch, expected_color in zip(legend.get_patches(), expected_colors):
            observed_color = patch.get_facecolor()[:3]
            normalized_color = np.array(expected_color) / 255.0

            np.testing.assert_allclose(observed_color, normalized_color)

    def test_no_individual_axis_legends(self):
        for axis in self.figure.axes:
            self.assertIsNone(axis.get_legend())

    def test_masks_use_grayscale_colormap(self):
        for index in (1, 3, 4):
            displayed_mask = self.figure.axes[index].images[0]

            self.assertEqual(displayed_mask.get_cmap().name, "gray")

    def test_masks_have_fixed_color_limits(self):
        for index in (1, 3, 4):
            displayed_mask = self.figure.axes[index].images[0]

            self.assertEqual(displayed_mask.get_clim(), (0.0, 1.0))

    def test_all_axes_are_hidden(self):
        for axis in self.figure.axes:
            self.assertFalse(axis.axison)

    def test_figure_size(self):
        np.testing.assert_allclose(self.figure.get_size_inches(), [15, 10])

    def test_subplot_horizontal_spacing(self):
        self.assertAlmostEqual(self.figure.subplotpars.wspace, 0.08)

    def test_subplot_vertical_spacing(self):
        self.assertAlmostEqual(self.figure.subplotpars.hspace, 0.25)

    def test_subplot_margins(self):
        subplot_parameters = self.figure.subplotpars

        self.assertAlmostEqual(subplot_parameters.left, 0.03)
        self.assertAlmostEqual(subplot_parameters.right, 0.97)
        self.assertAlmostEqual(subplot_parameters.bottom, 0.10)
        self.assertAlmostEqual(subplot_parameters.top, 0.90)

    def test_grayscale_image_is_rejected(self):
        invalid_image = self.image[:, :, 0]

        with self.assertRaises(ValueError):
            create_comparison_figure(invalid_image, self.target, self.prediction_a, self.prediction_b, "A", "B")

    def test_single_channel_image_is_rejected(self):
        invalid_image = self.image[:, :, :1]

        with self.assertRaises(ValueError):
            create_comparison_figure(invalid_image, self.target, self.prediction_a, self.prediction_b, "A", "B")

    def test_rgba_image_is_rejected(self):
        alpha_channel = np.full((*self.image.shape[:2], 1), 255, dtype=np.uint8)
        invalid_image = np.concatenate((self.image, alpha_channel), axis=-1)

        with self.assertRaises(ValueError):
            create_comparison_figure(invalid_image, self.target, self.prediction_a, self.prediction_b, "A", "B")

    def test_image_with_invalid_spatial_dimensions_is_rejected(self):
        invalid_image = self.image[:-1, :, :]

        with self.assertRaises(ValueError):
            create_comparison_figure(invalid_image, self.target, self.prediction_a, self.prediction_b, "A", "B")

    def test_prediction_a_with_invalid_shape_is_rejected(self):
        invalid_prediction = self.prediction_a[:-1, :]

        with self.assertRaises(ValueError):
            create_comparison_figure(self.image, self.target, invalid_prediction, self.prediction_b, "A", "B")

    def test_prediction_b_with_invalid_shape_is_rejected(self):
        invalid_prediction = self.prediction_b[:-1, :]

        with self.assertRaises(ValueError):
            create_comparison_figure(self.image, self.target, self.prediction_a, invalid_prediction, "A", "B")

    def test_non_binary_target_is_rejected(self):
        invalid_target = self.target.copy()
        invalid_target[0, 0] = 2

        with self.assertRaises(ValueError):
            create_comparison_figure(self.image, invalid_target, self.prediction_a, self.prediction_b, "A", "B")

    def test_non_binary_prediction_a_is_rejected(self):
        invalid_prediction = self.prediction_a.copy()
        invalid_prediction[0, 0] = 255

        with self.assertRaises(ValueError):
            create_comparison_figure(self.image, self.target, invalid_prediction, self.prediction_b, "A", "B")

    def test_non_binary_prediction_b_is_rejected(self):
        invalid_prediction = self.prediction_b.copy()
        invalid_prediction[0, 0] = 255

        with self.assertRaises(ValueError):
            create_comparison_figure(self.image, self.target, self.prediction_a, invalid_prediction, "A", "B")

    def test_probabilistic_prediction_is_rejected(self):
        invalid_prediction = self.prediction_a.astype(np.float32)
        invalid_prediction[0, 0] = 0.5

        with self.assertRaises(ValueError):
            create_comparison_figure(self.image, self.target, invalid_prediction, self.prediction_b, "A", "B")

    def test_three_dimensional_prediction_is_rejected(self):
        invalid_prediction = self.prediction_a[:, :, np.newaxis]

        with self.assertRaises(ValueError):
            create_comparison_figure(self.image, self.target, invalid_prediction, self.prediction_b, "A", "B")

    def test_empty_inputs_are_rejected(self):
        empty_image = np.empty((0, 0, 3), dtype=np.uint8)
        empty_mask = np.empty((0, 0), dtype=np.uint8)

        with self.assertRaises(ValueError):
            create_comparison_figure(empty_image, empty_mask, empty_mask, empty_mask, "A", "B")

    def test_original_image_is_not_modified(self):
        original_image = self.image.copy()

        figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure)

        np.testing.assert_array_equal(self.image, original_image)

    def test_target_is_not_modified(self):
        original_target = self.target.copy()

        figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure)

        np.testing.assert_array_equal(self.target, original_target)

    def test_prediction_a_is_not_modified(self):
        original_prediction = self.prediction_a.copy()

        figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure)

        np.testing.assert_array_equal(self.prediction_a, original_prediction)

    def test_prediction_b_is_not_modified(self):
        original_prediction = self.prediction_b.copy()

        figure = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure)

        np.testing.assert_array_equal(self.prediction_b, original_prediction)

    def test_successive_calls_return_distinct_figures(self):
        figure_a = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_a)

        figure_b = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_b)

        self.assertIsNot(figure_a, figure_b)

    def test_successive_figures_have_independent_axes(self):
        figure_a = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_a)

        figure_b = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_b)

        for axis_a, axis_b in zip(figure_a.axes, figure_b.axes):
            self.assertIsNot(axis_a, axis_b)

    def test_modifying_one_figure_does_not_affect_another(self):
        figure_a = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_a)

        figure_b = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_b)

        figure_a.axes[0].set_title("Modified title")

        self.assertEqual(figure_b.axes[0].get_title(), "Original image")

    def test_closing_one_figure_does_not_close_another(self):
        figure_a = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_a)

        figure_b = create_comparison_figure(self.image, self.target, self.prediction_a, self.prediction_b, "A", "B")
        self.addCleanup(plt.close, figure_b)

        plt.close(figure_a)

        self.assertFalse(plt.fignum_exists(figure_a.number))
        self.assertTrue(plt.fignum_exists(figure_b.number))

class TestSaveFigure(unittest.TestCase):
    """Test figure saving and output path management."""

    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        self.output_directory = Path(self.temporary_directory.name)

        self.figure, self.axis = plt.subplots(figsize=(3, 2))
        self.addCleanup(plt.close, self.figure)

        self.axis.plot([0, 1, 2], [0, 1, 4])

    def test_returns_path_object(self):
        output_path = self.output_directory / "figure.png"

        result = save_figure(self.figure, output_path)

        self.assertIsInstance(result, Path)

    def test_returns_expected_output_path(self):
        output_path = self.output_directory / "figure.png"

        result = save_figure(self.figure, output_path)

        self.assertEqual(result, output_path)

    def test_accepts_string_output_path(self):
        output_path = self.output_directory / "figure.png"

        result = save_figure(self.figure, str(output_path))

        self.assertEqual(result, output_path)
        self.assertTrue(output_path.is_file())

    def test_creates_output_file(self):
        output_path = self.output_directory / "figure.png"

        save_figure(self.figure, output_path)

        self.assertTrue(output_path.is_file())

    def test_creates_non_empty_file(self):
        output_path = self.output_directory / "figure.png"

        save_figure(self.figure, output_path)

        self.assertGreater(output_path.stat().st_size, 0)

    def test_creates_missing_parent_directory(self):
        output_path = self.output_directory / "figures" / "figure.png"

        self.assertFalse(output_path.parent.exists())

        save_figure(self.figure, output_path)

        self.assertTrue(output_path.parent.is_dir())
        self.assertTrue(output_path.is_file())

    def test_creates_nested_parent_directories(self):
        output_path = self.output_directory / "figures" / "baselines" / "validation" / "figure.png"

        self.assertFalse(output_path.parent.exists())

        save_figure(self.figure, output_path)

        self.assertTrue(output_path.parent.is_dir())
        self.assertTrue(output_path.is_file())

    def test_saved_png_has_valid_signature(self):
        output_path = self.output_directory / "figure.png"

        save_figure(self.figure, output_path)

        with output_path.open("rb") as file:
            signature = file.read(8)

        self.assertEqual(signature, b"\x89PNG\r\n\x1a\n")

    def test_zero_dpi_is_rejected(self):
        output_path = self.output_directory / "figure.png"

        with self.assertRaises(ValueError):
            save_figure(self.figure, output_path, dpi=0)

    def test_negative_dpi_is_rejected(self):
        output_path = self.output_directory / "figure.png"

        with self.assertRaises(ValueError):
            save_figure(self.figure, output_path, dpi=-150)

    def test_missing_file_extension_is_rejected(self):
        output_path = self.output_directory / "figure"

        with self.assertRaises(ValueError):
            save_figure(self.figure, output_path)

    def test_unsupported_file_extension_is_rejected(self):
        output_path = self.output_directory / "figure.invalidformat"

        with self.assertRaises(ValueError):
            save_figure(self.figure, output_path)

        self.assertFalse(output_path.exists())

    def test_invalid_dpi_does_not_create_parent_directory(self):
        output_path = self.output_directory / "invalid_dpi" / "figure.png"

        with self.assertRaises(ValueError):
            save_figure(self.figure, output_path, dpi=0)

        self.assertFalse(output_path.parent.exists())

    def test_missing_extension_does_not_create_parent_directory(self):
        output_path = self.output_directory / "missing_extension" / "figure"

        with self.assertRaises(ValueError):
            save_figure(self.figure, output_path)

        self.assertFalse(output_path.parent.exists())

    def test_figure_remains_open_after_saving(self):
        output_path = self.output_directory / "figure.png"

        save_figure(self.figure, output_path)

        self.assertTrue(plt.fignum_exists(self.figure.number))

    def test_saving_does_not_modify_figure_content(self):
        output_path = self.output_directory / "figure.png"

        original_axes = list(self.figure.axes)
        original_lines = list(self.axis.lines)
        original_x_data = self.axis.lines[0].get_xdata().copy()
        original_y_data = self.axis.lines[0].get_ydata().copy()

        save_figure(self.figure, output_path)

        self.assertEqual(list(self.figure.axes), original_axes)
        self.assertEqual(list(self.axis.lines), original_lines)
        np.testing.assert_array_equal(self.axis.lines[0].get_xdata(), original_x_data)
        np.testing.assert_array_equal(self.axis.lines[0].get_ydata(), original_y_data)

    def test_same_figure_can_be_saved_multiple_times(self):
        first_path = self.output_directory / "first.png"
        second_path = self.output_directory / "second.png"

        save_figure(self.figure, first_path)
        save_figure(self.figure, second_path)

        self.assertTrue(first_path.is_file())
        self.assertTrue(second_path.is_file())
        self.assertGreater(first_path.stat().st_size, 0)
        self.assertGreater(second_path.stat().st_size, 0)

    def test_existing_file_can_be_overwritten(self):
        output_path = self.output_directory / "figure.png"

        output_path.write_bytes(b"Previous file content")

        save_figure(self.figure, output_path)

        with Image.open(output_path) as saved_image:
            saved_image.load()
            self.assertEqual(saved_image.format, "PNG")

    def test_higher_dpi_produces_larger_image_dimensions(self):
        low_resolution_path = self.output_directory / "low_resolution.png"
        high_resolution_path = self.output_directory / "high_resolution.png"

        save_figure(self.figure, low_resolution_path, dpi=75)
        save_figure(self.figure, high_resolution_path, dpi=150)

        with Image.open(low_resolution_path) as low_resolution_image:
            low_width, low_height = low_resolution_image.size

        with Image.open(high_resolution_path) as high_resolution_image:
            high_width, high_height = high_resolution_image.size

        self.assertGreater(high_width, low_width)
        self.assertGreater(high_height, low_height)

    def test_saved_png_can_be_decoded(self):
        output_path = self.output_directory / "figure.png"

        save_figure(self.figure, output_path)

        with Image.open(output_path) as saved_image:
            saved_image.load()

            self.assertEqual(saved_image.format, "PNG")
            self.assertGreater(saved_image.width, 0)
            self.assertGreater(saved_image.height, 0)