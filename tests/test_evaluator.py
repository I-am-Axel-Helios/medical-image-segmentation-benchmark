import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd

from src.evaluation.evaluator import load_image_and_mask, evaluate_prediction, aggregate_segmentation_metrics, read_image
from src.evaluation.metrics import compute_metrics_from_counts
from src.models.baseline import predict_all_background, predict_all_foreground


class TestLoadImageAndMask(unittest.TestCase):
    """Test image loading, RGB conversion and binary mask preprocessing."""

    def setUp(self):
        """Create temporary synthetic image and mask files."""
        self.temp_directory = TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)

        self.image_path = Path(self.temp_directory.name) / "image.png"
        self.mask_path = Path(self.temp_directory.name) / "mask.png"

        self.image_bgr = np.zeros((4, 5, 3), dtype=np.uint8)
        self.image_bgr[:, :] = [10, 20, 200]

        self.raw_mask = np.array([
            [0, 10, 127, 128, 255],
            [0, 50, 100, 150, 200],
            [255, 255, 0, 0, 127],
            [128, 0, 255, 0, 100]
        ], dtype=np.uint8)

        self.assertTrue(cv2.imwrite(str(self.image_path), self.image_bgr))
        self.assertTrue(cv2.imwrite(str(self.mask_path), self.raw_mask))

    def test_image_shape(self):
        """Verify that image dimensions are preserved."""
        image, _ = load_image_and_mask(self.image_path, self.mask_path)
        self.assertEqual(image.shape, (4, 5, 3))

    def test_mask_shape(self):
        """Verify that mask dimensions are preserved."""
        _, mask = load_image_and_mask(self.image_path, self.mask_path)
        self.assertEqual(mask.shape, (4, 5))

    def test_output_dtypes(self):
        """Verify that both outputs use uint8."""
        image, mask = load_image_and_mask(self.image_path, self.mask_path)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(mask.dtype, np.uint8)

    def test_rgb_conversion(self):
        """Verify that BGR channels are correctly converted to RGB."""
        image, _ = load_image_and_mask(self.image_path, self.mask_path)
        expected = np.zeros((4, 5, 3), dtype=np.uint8)
        expected[:, :] = [200, 20, 10]
        np.testing.assert_array_equal(image, expected)

    def test_mask_binarization(self):
        """Verify binary mask values and threshold boundaries."""
        _, mask = load_image_and_mask(self.image_path, self.mask_path)

        expected = np.array([
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
            [1, 1, 0, 0, 0],
            [1, 0, 1, 0, 0]
        ], dtype=np.uint8)

        np.testing.assert_array_equal(mask, expected)

    def test_positive_pixel_count(self):
        """Verify that binarization preserves the expected foreground count."""
        _, mask = load_image_and_mask(self.image_path, self.mask_path)
        self.assertEqual(int(mask.sum()), 8)

    def test_missing_image(self):
        """Verify that a missing image raises an exception."""
        missing_path = Path(self.temp_directory.name) / "missing_image.png"

        with self.assertRaisesRegex(ValueError, "Unable to load image"):
            load_image_and_mask(missing_path, self.mask_path)

    def test_missing_mask(self):
        """Verify that a missing mask raises an exception."""
        missing_path = Path(self.temp_directory.name) / "missing_mask.png"

        with self.assertRaisesRegex(ValueError, "Unable to load mask"):
            load_image_and_mask(self.image_path, missing_path)

    def test_shape_mismatch(self):
        """Verify that inconsistent spatial dimensions are rejected."""
        invalid_mask = np.zeros((3, 5), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.mask_path), invalid_mask))

        with self.assertRaisesRegex(ValueError, "dimensions do not match"):
            load_image_and_mask(self.image_path, self.mask_path)


class TestEvaluatePrediction(unittest.TestCase):
    """Test individual prediction evaluation and baseline integration."""

    def setUp(self):
        """Create a synthetic image, target and prediction."""
        self.image = np.zeros((4, 4, 3), dtype=np.uint8)

        self.target = np.array([
            [0, 0, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [0, 0, 0, 0]
        ], dtype=np.uint8)

        self.prediction = np.array([
            [0, 0, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 0, 0]
        ], dtype=np.uint8)

    def predictor(self, image):
        """Return a predefined synthetic prediction."""
        return self.prediction.copy()

    def test_confusion_counts(self):
        """Verify the four confusion counts."""
        results = evaluate_prediction(self.image, self.target, self.predictor)

        self.assertEqual(results["tp"], 3)
        self.assertEqual(results["tn"], 11)
        self.assertEqual(results["fp"], 1)
        self.assertEqual(results["fn"], 1)

    def test_segmentation_metrics(self):
        """Verify all eight segmentation metrics."""
        results = evaluate_prediction(self.image, self.target, self.predictor)

        expected = {
            "accuracy": 14 / 16,
            "precision": 3 / 4,
            "recall": 3 / 4,
            "specificity": 11 / 12,
            "balanced_accuracy": (3 / 4 + 11 / 12) / 2,
            "dice": 3 / 4,
            "iou": 3 / 5,
            "f1_score": 3 / 4
        }

        for name, value in expected.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(results[name], value)

    def test_result_keys(self):
        """Verify that all expected evaluation indicators are returned."""
        results = evaluate_prediction(self.image, self.target, self.predictor)

        expected_keys = {
            "tp", "tn", "fp", "fn",
            "accuracy", "precision", "recall", "specificity",
            "balanced_accuracy", "dice", "iou", "f1_score",
            "inference_time_ms"
        }

        self.assertEqual(set(results.keys()), expected_keys)

    def test_inference_time(self):
        """Verify that inference time is finite and non-negative."""
        results = evaluate_prediction(self.image, self.target, self.predictor)
        inference_time = results["inference_time_ms"]

        self.assertTrue(np.isfinite(inference_time))
        self.assertGreaterEqual(inference_time, 0.0)

    def test_predictor_called_once(self):
        """Verify that the predictor is called exactly once."""
        calls = []

        def tracked_predictor(image):
            """Record the received image and return a prediction."""
            calls.append(image)
            return self.prediction.copy()

        evaluate_prediction(self.image, self.target, tracked_predictor)

        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0], self.image)

    def test_input_not_modified(self):
        """Verify that evaluation with a non-mutating predictor preserves inputs."""
        original_image = self.image.copy()
        original_target = self.target.copy()

        evaluate_prediction(self.image, self.target, self.predictor)

        np.testing.assert_array_equal(self.image, original_image)
        np.testing.assert_array_equal(self.target, original_target)

    def test_invalid_prediction_shape(self):
        """Verify that predictions with incorrect dimensions are rejected."""
        def invalid_predictor(image):
            """Return a prediction with incorrect spatial dimensions."""
            return np.zeros((3, 4), dtype=np.uint8)

        with self.assertRaises(ValueError):
            evaluate_prediction(self.image, self.target, invalid_predictor)

    def test_non_binary_prediction(self):
        """Verify that non-binary predictions are rejected."""
        def invalid_predictor(image):
            """Return a prediction containing invalid binary labels."""
            return np.full((4, 4), 2, dtype=np.uint8)

        with self.assertRaises(ValueError):
            evaluate_prediction(self.image, self.target, invalid_predictor)

    def test_all_background_integration(self):
        """Verify integration with the all-background baseline."""
        results = evaluate_prediction(self.image, self.target, predict_all_background)

        self.assertEqual(results["tp"], 0)
        self.assertEqual(results["tn"], 12)
        self.assertEqual(results["fp"], 0)
        self.assertEqual(results["fn"], 4)
        self.assertAlmostEqual(results["accuracy"], 0.75)
        self.assertAlmostEqual(results["dice"], 0.0)

    def test_all_foreground_integration(self):
        """Verify integration with the all-foreground baseline."""
        results = evaluate_prediction(self.image, self.target, predict_all_foreground)

        self.assertEqual(results["tp"], 4)
        self.assertEqual(results["tn"], 0)
        self.assertEqual(results["fp"], 12)
        self.assertEqual(results["fn"], 0)
        self.assertAlmostEqual(results["accuracy"], 0.25)
        self.assertAlmostEqual(results["dice"], 0.4)


class TestAggregateSegmentationMetrics(unittest.TestCase):
    """Test macro and micro aggregation of segmentation results."""

    def setUp(self):
        """Create two synthetic individual evaluation results."""
        self.counts_a = {"tp": 240, "tn": 600, "fp": 60, "fn": 60}
        self.counts_b = {"tp": 400, "tn": 1500, "fp": 50, "fn": 250}

        self.metrics_a = compute_metrics_from_counts(**self.counts_a)
        self.metrics_b = compute_metrics_from_counts(**self.counts_b)

        self.result_a = {**self.counts_a, **self.metrics_a, "inference_time_ms": 10.0}
        self.result_b = {**self.counts_b, **self.metrics_b, "inference_time_ms": 30.0}

        self.results = pd.DataFrame([self.result_a, self.result_b])

    def test_num_images(self):
        """Verify the number of evaluated images."""
        aggregated = aggregate_segmentation_metrics(self.results)
        self.assertEqual(aggregated["num_images"], 2)

    def test_confusion_counts(self):
        """Verify the aggregation of confusion counts."""
        aggregated = aggregate_segmentation_metrics(self.results)

        self.assertEqual(aggregated["tp"], 640)
        self.assertEqual(aggregated["tn"], 2100)
        self.assertEqual(aggregated["fp"], 110)
        self.assertEqual(aggregated["fn"], 310)

    def test_macro_metrics(self):
        """Verify the arithmetic mean of individual metrics."""
        aggregated = aggregate_segmentation_metrics(self.results)

        for name in self.metrics_a:
            with self.subTest(metric=name):
                expected = (self.metrics_a[name] + self.metrics_b[name]) / 2
                self.assertAlmostEqual(aggregated[f"macro_{name}"], expected)

    def test_micro_metrics(self):
        """Verify metrics computed from cumulative confusion counts."""
        aggregated = aggregate_segmentation_metrics(self.results)
        expected = compute_metrics_from_counts(tp=640, tn=2100, fp=110, fn=310)

        for name, value in expected.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(aggregated[f"micro_{name}"], value)

    def test_macro_dice(self):
        """Verify the macro Dice against a manually computed value."""
        aggregated = aggregate_segmentation_metrics(self.results)
        expected = (480 / 600 + 800 / 1100) / 2

        self.assertAlmostEqual(aggregated["macro_dice"], expected)

    def test_micro_dice(self):
        """Verify the micro Dice against a manually computed value."""
        aggregated = aggregate_segmentation_metrics(self.results)
        expected = 1280 / 1700

        self.assertAlmostEqual(aggregated["micro_dice"], expected)

    def test_metric_standard_deviations(self):
        """Verify population standard deviations of individual metrics."""
        aggregated = aggregate_segmentation_metrics(self.results)

        for name in self.metrics_a:
            with self.subTest(metric=name):
                expected = abs(self.metrics_a[name] - self.metrics_b[name]) / 2
                self.assertAlmostEqual(aggregated[f"std_{name}"], expected)

    def test_inference_time_statistics(self):
        """Verify all inference time statistics."""
        aggregated = aggregate_segmentation_metrics(self.results)

        expected = {
            "mean_inference_time_ms": 20.0,
            "std_inference_time_ms": 10.0,
            "median_inference_time_ms": 20.0,
            "min_inference_time_ms": 10.0,
            "max_inference_time_ms": 30.0
        }

        for name, value in expected.items():
            with self.subTest(indicator=name):
                self.assertAlmostEqual(aggregated[name], value)

    def test_dice_f1_relationship(self):
        """Verify Dice and F1 equivalence for both aggregation methods."""
        aggregated = aggregate_segmentation_metrics(self.results)

        self.assertAlmostEqual(aggregated["macro_dice"], aggregated["macro_f1_score"])
        self.assertAlmostEqual(aggregated["micro_dice"], aggregated["micro_f1_score"])

    def test_micro_dice_iou_relationship(self):
        """Verify the mathematical relationship between micro Dice and IoU."""
        aggregated = aggregate_segmentation_metrics(self.results)
        micro_iou = aggregated["micro_iou"]
        expected_dice = 2 * micro_iou / (1 + micro_iou)

        self.assertAlmostEqual(aggregated["micro_dice"], expected_dice)

    def test_single_image(self):
        """Verify aggregation when only one image is evaluated."""
        aggregated = aggregate_segmentation_metrics(self.results.iloc[[0]])

        self.assertEqual(aggregated["num_images"], 1)

        for name, value in self.metrics_a.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(aggregated[f"macro_{name}"], value)
                self.assertAlmostEqual(aggregated[f"micro_{name}"], value)
                self.assertAlmostEqual(aggregated[f"std_{name}"], 0.0)

        self.assertAlmostEqual(aggregated["mean_inference_time_ms"], 10.0)
        self.assertAlmostEqual(aggregated["std_inference_time_ms"], 0.0)

    def test_input_not_modified(self):
        """Verify that aggregation preserves the original DataFrame."""
        original_results = self.results.copy(deep=True)

        aggregate_segmentation_metrics(self.results)

        pd.testing.assert_frame_equal(self.results, original_results)

    def test_result_keys(self):
        """Verify the completeness of the aggregated indicators."""
        aggregated = aggregate_segmentation_metrics(self.results)

        expected_keys = {"num_images", "tp", "tn", "fp", "fn"}

        for name in self.metrics_a:
            expected_keys.update({f"macro_{name}", f"micro_{name}", f"std_{name}"})

        expected_keys.update({
            "mean_inference_time_ms",
            "std_inference_time_ms",
            "median_inference_time_ms",
            "min_inference_time_ms",
            "max_inference_time_ms"
        })

        self.assertEqual(set(aggregated.keys()), expected_keys)
        self.assertEqual(len(aggregated), 34)


class TestReadImage(unittest.TestCase):
    """Test image decoding and Unicode path compatibility."""

    def setUp(self):
        """Create a temporary directory and a reference color image."""
        self.temp_directory = TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)

        self.root = Path(self.temp_directory.name)
        self.image = np.zeros((8, 12, 3), dtype=np.uint8)

        self.image[:, :, 0] = 30
        self.image[:, :, 1] = 100
        self.image[:, :, 2] = 200

        self.image_path = self.root / "image.png"

        success, encoded = cv2.imencode(".png", self.image)

        self.assertTrue(success)

        self.encoded_image = encoded.tobytes()
        self.image_path.write_bytes(self.encoded_image)

    def test_color_image(self):
        """Verify that a color image is decoded without modification."""
        decoded = read_image(self.image_path, cv2.IMREAD_COLOR)

        self.assertEqual(decoded.shape, (8, 12, 3))
        self.assertEqual(decoded.dtype, np.uint8)

        np.testing.assert_array_equal(decoded, self.image)

    def test_grayscale_image(self):
        """Verify that an image can be decoded in grayscale."""
        decoded = read_image(self.image_path, cv2.IMREAD_GRAYSCALE)

        self.assertEqual(decoded.shape, (8, 12))
        self.assertEqual(decoded.dtype, np.uint8)

    def test_unicode_path(self):
        """Verify that image paths containing Unicode characters are supported."""
        unicode_directory = self.root / "Université"
        unicode_directory.mkdir()

        unicode_path = unicode_directory / "image_médicale.png"
        unicode_path.write_bytes(self.encoded_image)

        decoded = read_image(unicode_path)

        np.testing.assert_array_equal(decoded, self.image)

    def test_missing_file(self):
        """Verify that a missing file raises an exception."""
        missing_path = self.root / "missing.png"

        with self.assertRaisesRegex(ValueError, "Unable to load image"):
            read_image(missing_path)

    def test_empty_file(self):
        """Verify that an empty file raises an exception."""
        empty_path = self.root / "empty.png"
        empty_path.write_bytes(b"")

        with self.assertRaisesRegex(ValueError, "Unable to decode empty image file"):
            read_image(empty_path)

    def test_corrupted_file(self):
        """Verify that invalid image content raises an exception."""
        corrupted_path = self.root / "corrupted.png"
        corrupted_path.write_bytes(b"This is not a valid image.")

        with self.assertRaisesRegex(ValueError, "Unable to decode image"):
            read_image(corrupted_path)

    def test_string_path(self):
        """Verify that string paths are supported."""
        decoded = read_image(str(self.image_path))

        np.testing.assert_array_equal(decoded, self.image)