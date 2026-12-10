import unittest
import numpy as np

from src.evaluation.metrics import compute_confusion_counts, safe_divide, compute_metrics_from_counts, compute_segmentation_metrics


class TestConfusionCounts(unittest.TestCase):

    def test_partial_overlap(self):
        target = np.array([[1, 1], [0, 0]])
        prediction = np.array([[1, 0], [1, 0]])

        counts = compute_confusion_counts(prediction, target)

        self.assertEqual(counts, {"tp": 1, "tn": 1, "fp": 1, "fn": 1})

    def test_perfect_prediction(self):
        target = np.array([[1, 1], [0, 0]])
        prediction = target.copy()

        counts = compute_confusion_counts(prediction, target)

        self.assertEqual(counts, {"tp": 2, "tn": 2, "fp": 0, "fn": 0})

    def test_no_overlap(self):
        target = np.array([[1, 1], [0, 0]])
        prediction = 1 - target

        counts = compute_confusion_counts(prediction, target)

        self.assertEqual(counts, {"tp": 0, "tn": 0, "fp": 2, "fn": 2})

    def test_shape_mismatch(self):
        target = np.zeros((2, 2))
        prediction = np.zeros((3, 3))

        with self.assertRaises(ValueError):
            compute_confusion_counts(prediction, target)

    def test_empty_arrays(self):
        target = np.array([])
        prediction = np.array([])

        with self.assertRaises(ValueError):
            compute_confusion_counts(prediction, target)

    def test_non_binary_prediction(self):
        target = np.array([[0, 1], [1, 0]])
        prediction = np.array([[0, 255], [1, 0]])

        with self.assertRaises(ValueError):
            compute_confusion_counts(prediction, target)

    def test_non_binary_target(self):
        target = np.array([[0, 0.5], [1, 0]])
        prediction = np.array([[0, 1], [1, 0]])

        with self.assertRaises(ValueError):
            compute_confusion_counts(prediction, target)


class TestSafeDivide(unittest.TestCase):

    def test_normal_division(self):
        self.assertAlmostEqual(safe_divide(3, 4), 0.75)

    def test_zero_numerator(self):
        self.assertEqual(safe_divide(0, 5), 0.0)

    def test_default_zero_division(self):
        self.assertEqual(safe_divide(0, 0), 0.0)

    def test_custom_zero_division(self):
        self.assertEqual(safe_divide(0, 0, zero_division=1.0), 1.0)


class TestMetricsFromCounts(unittest.TestCase):

    def test_perfect_segmentation(self):
        metrics = compute_metrics_from_counts(tp=2, tn=2, fp=0, fn=0)

        for name, value in metrics.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(value, 1.0)

    def test_partial_overlap(self):
        metrics = compute_metrics_from_counts(tp=3, tn=11, fp=1, fn=1)

        expected = {
            "accuracy": 0.875,
            "precision": 0.75,
            "recall": 0.75,
            "specificity": 11 / 12,
            "balanced_accuracy": 5 / 6,
            "dice": 0.75,
            "iou": 0.6,
            "f1_score": 0.75,
        }

        self.assertEqual(set(metrics), set(expected))

        for name, value in expected.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(metrics[name], value)

    def test_no_overlap(self):
        metrics = compute_metrics_from_counts(tp=0, tn=0, fp=2, fn=2)

        for name, value in metrics.items():
            with self.subTest(metric=name):
                self.assertEqual(value, 0.0)

    def test_all_background_prediction(self):
        metrics = compute_metrics_from_counts(tp=0, tn=2, fp=0, fn=2)

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["specificity"], 1.0)
        self.assertEqual(metrics["dice"], 0.0)
        self.assertEqual(metrics["iou"], 0.0)

    def test_all_foreground_prediction(self):
        metrics = compute_metrics_from_counts(tp=2, tn=0, fp=2, fn=0)

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["specificity"], 0.0)
        self.assertAlmostEqual(metrics["dice"], 2 / 3)
        self.assertEqual(metrics["iou"], 0.5)

    def test_both_masks_empty(self):
        metrics = compute_metrics_from_counts(tp=0, tn=4, fp=0, fn=0)

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["specificity"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 0.5)
        self.assertEqual(metrics["dice"], 1.0)
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)

    def test_both_masks_full(self):
        metrics = compute_metrics_from_counts(tp=4, tn=0, fp=0, fn=0)

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["specificity"], 0.0)
        self.assertEqual(metrics["balanced_accuracy"], 0.5)
        self.assertEqual(metrics["dice"], 1.0)
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)

    def test_negative_counts(self):
        with self.assertRaises(ValueError):
            compute_metrics_from_counts(tp=-1, tn=4, fp=0, fn=0)

    def test_zero_total(self):
        with self.assertRaises(ValueError):
            compute_metrics_from_counts(tp=0, tn=0, fp=0, fn=0)

    def test_metric_relationships(self):
        metrics = compute_metrics_from_counts(tp=8, tn=86, fp=4, fn=2)

        dice = metrics["dice"]
        iou = metrics["iou"]
        precision = metrics["precision"]
        recall = metrics["recall"]

        self.assertAlmostEqual(dice, 2 * iou / (1 + iou))
        self.assertAlmostEqual(dice, metrics["f1_score"])
        self.assertAlmostEqual(dice, 2 * precision * recall / (precision + recall))

    def test_metric_bounds(self):
        metrics = compute_metrics_from_counts(tp=8, tn=86, fp=4, fn=2)

        for name, value in metrics.items():
            with self.subTest(metric=name):
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)


class TestSegmentationMetrics(unittest.TestCase):

    def test_end_to_end_metrics(self):
        target = np.array([[1, 1], [0, 0]])
        prediction = np.array([[1, 0], [1, 0]])

        metrics = compute_segmentation_metrics(prediction, target)

        self.assertAlmostEqual(metrics["dice"], 0.5)
        self.assertAlmostEqual(metrics["iou"], 1 / 3)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)

    def test_consistency_with_confusion_counts(self):
        target = np.array([[1, 1], [0, 0]])
        prediction = np.array([[1, 0], [1, 0]])

        counts = compute_confusion_counts(prediction, target)
        expected = compute_metrics_from_counts(**counts)
        actual = compute_segmentation_metrics(prediction, target)

        self.assertEqual(actual, expected)

    def test_invalid_input_propagation(self):
        target = np.zeros((2, 2))
        prediction = np.zeros((3, 3))

        with self.assertRaises(ValueError):
            compute_segmentation_metrics(prediction, target)