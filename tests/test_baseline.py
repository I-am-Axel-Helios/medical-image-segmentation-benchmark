import unittest
import numpy as np

from src.models.baseline import predict_all_background, predict_all_foreground
from src.evaluation.metrics import compute_segmentation_metrics


class TestTrivialBaselines(unittest.TestCase):

    def setUp(self):
        self.image = np.random.default_rng(42).integers(0, 256, size=(128, 256, 3), dtype=np.uint8)
        self.predictors = (predict_all_background, predict_all_foreground)

    def test_output_shape(self):
        for predictor in self.predictors:
            with self.subTest(predictor=predictor.__name__):
                self.assertEqual(predictor(self.image).shape, (128, 256))

    def test_output_dtype(self):
        for predictor in self.predictors:
            with self.subTest(predictor=predictor.__name__):
                self.assertEqual(predictor(self.image).dtype, np.uint8)

    def test_all_background_values(self):
        prediction = predict_all_background(self.image)
        self.assertTrue(np.all(prediction == 0))

    def test_all_foreground_values(self):
        prediction = predict_all_foreground(self.image)
        self.assertTrue(np.all(prediction == 1))

    def test_grayscale_image(self):
        grayscale = np.zeros((64, 128), dtype=np.uint8)

        for predictor in self.predictors:
            with self.subTest(predictor=predictor.__name__):
                self.assertEqual(predictor(grayscale).shape, (64, 128))

    def test_content_independence(self):
        dark_image = np.zeros_like(self.image)
        bright_image = np.full_like(self.image, 255)

        for predictor in self.predictors:
            with self.subTest(predictor=predictor.__name__):
                np.testing.assert_array_equal(predictor(dark_image), predictor(bright_image))

    def test_input_not_modified(self):
        original_image = self.image.copy()

        for predictor in self.predictors:
            with self.subTest(predictor=predictor.__name__):
                predictor(self.image)
                np.testing.assert_array_equal(self.image, original_image)


class TestBaselineMetricsIntegration(unittest.TestCase):

    def setUp(self):
        self.image = np.zeros((4, 4, 3), dtype=np.uint8)
        self.target = np.zeros((4, 4), dtype=np.uint8)
        self.target[1:3, 1:3] = 1

    def test_all_background_metrics(self):
        prediction = predict_all_background(self.image)
        metrics = compute_segmentation_metrics(prediction, self.target)

        expected = {
            "accuracy": 0.75,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 1.0,
            "balanced_accuracy": 0.5,
            "dice": 0.0,
            "iou": 0.0,
            "f1_score": 0.0
        }

        for metric_name, expected_value in expected.items():
            with self.subTest(metric=metric_name):
                self.assertAlmostEqual(metrics[metric_name], expected_value)

    def test_all_foreground_metrics(self):
        prediction = predict_all_foreground(self.image)
        metrics = compute_segmentation_metrics(prediction, self.target)

        expected = {
            "accuracy": 0.25,
            "precision": 0.25,
            "recall": 1.0,
            "specificity": 0.0,
            "balanced_accuracy": 0.5,
            "dice": 0.4,
            "iou": 0.25,
            "f1_score": 0.4
        }

        for metric_name, expected_value in expected.items():
            with self.subTest(metric=metric_name):
                self.assertAlmostEqual(metrics[metric_name], expected_value)


if __name__ == "__main__":
    unittest.main()