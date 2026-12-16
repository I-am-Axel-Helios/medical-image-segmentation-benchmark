"""Tests for the segmentation robustness evaluation engine."""

import unittest

import numpy as np
import pandas as pd

from src.evaluation.robustness import (
    add_clean_reference,
    compute_binary_counts,
    compute_binary_metrics,
    evaluate_corrupted_sample,
    evaluate_robustness,
    get_corruption_conditions,
    safe_divide,
    summarize_robustness_results,
    validate_robustness_results,
)


class TestRobustness(unittest.TestCase):
    """Validate robustness evaluation and aggregation."""

    @classmethod
    def setUpClass(cls):
        generator = np.random.default_rng(42)

        cls.image = generator.integers(
            0, 256, size=(32, 32, 3), dtype=np.uint8
        )

        cls.mask = np.zeros((32, 32), dtype=np.uint8)
        cls.mask[8:24, 8:24] = 1

        cls.samples = [
            {
                "image": cls.image.copy(),
                "mask": cls.mask.copy(),
                "image_id": f"image_{index}",
            }
            for index in range(3)
        ]

        cls.results = evaluate_robustness(
            samples=cls.samples,
            model_name="dummy",
            predictor=lambda image: cls.mask.copy(),
        )

    def test_condition_count(self):
        self.assertEqual(len(get_corruption_conditions()), 12)

    def test_unique_conditions(self):
        conditions = get_corruption_conditions()

        self.assertEqual(len(set(conditions)), 12)

    def test_perfect_prediction_counts(self):
        counts = compute_binary_counts(self.mask, self.mask)

        self.assertEqual(counts["tp"], 256)
        self.assertEqual(counts["tn"], 768)
        self.assertEqual(counts["fp"], 0)
        self.assertEqual(counts["fn"], 0)

    def test_background_prediction_counts(self):
        prediction = np.zeros_like(self.mask)
        counts = compute_binary_counts(prediction, self.mask)

        self.assertEqual(counts["tp"], 0)
        self.assertEqual(counts["tn"], 768)
        self.assertEqual(counts["fp"], 0)
        self.assertEqual(counts["fn"], 256)

    def test_foreground_prediction_counts(self):
        prediction = np.ones_like(self.mask)
        counts = compute_binary_counts(prediction, self.mask)

        self.assertEqual(counts["tp"], 256)
        self.assertEqual(counts["tn"], 0)
        self.assertEqual(counts["fp"], 768)
        self.assertEqual(counts["fn"], 0)

    def test_mismatched_mask_shapes(self):
        with self.assertRaises(ValueError):
            compute_binary_counts(self.mask, self.mask[:16])

    def test_non_binary_prediction(self):
        with self.assertRaises(ValueError):
            compute_binary_counts(self.mask * 255, self.mask)

    def test_non_binary_target(self):
        with self.assertRaises(ValueError):
            compute_binary_counts(self.mask, self.mask * 255)

    def test_empty_masks(self):
        mask = np.empty((0, 0), dtype=np.uint8)

        with self.assertRaises(ValueError):
            compute_binary_counts(mask, mask)

    def test_invalid_mask_dimensions(self):
        with self.assertRaises(ValueError):
            compute_binary_counts(self.image, self.image)

    def test_safe_divide(self):
        self.assertEqual(safe_divide(3, 4), 0.75)

    def test_safe_divide_zero(self):
        self.assertEqual(safe_divide(1, 0), 0.0)

    def test_safe_divide_custom_default(self):
        self.assertEqual(safe_divide(1, 0, default=1.0), 1.0)

    def test_perfect_metrics(self):
        counts = compute_binary_counts(self.mask, self.mask)
        metrics = compute_binary_metrics(counts)

        for metric in metrics.values():
            self.assertEqual(metric, 1.0)

    def test_known_metrics(self):
        counts = {"tp": 40, "tn": 50, "fp": 10, "fn": 20}
        metrics = compute_binary_metrics(counts)

        self.assertAlmostEqual(metrics["dice"], 80 / 110)
        self.assertAlmostEqual(metrics["iou"], 40 / 70)
        self.assertAlmostEqual(metrics["precision"], 40 / 50)
        self.assertAlmostEqual(metrics["recall"], 40 / 60)
        self.assertAlmostEqual(metrics["accuracy"], 90 / 120)

    def test_dice_equals_f1(self):
        counts = {"tp": 40, "tn": 50, "fp": 10, "fn": 20}
        metrics = compute_binary_metrics(counts)

        self.assertEqual(metrics["dice"], metrics["f1_score"])

    def test_single_sample_evaluation(self):
        result = evaluate_corrupted_sample(
            image=self.image,
            target=self.mask,
            image_id="image_1",
            model_name="dummy",
            predictor=lambda image: self.mask.copy(),
            corruption="gaussian_noise",
            severity="moderate",
        )

        self.assertEqual(result["dice"], 1.0)
        self.assertEqual(result["image_pixels"], 1024)
        self.assertEqual(result["positive_pixels"], 256)
        self.assertEqual(result["negative_pixels"], 768)
        self.assertGreater(result["image_mae"], 0.0)
        self.assertGreaterEqual(result["inference_time_ms"], 0.0)

    def test_predictor_receives_corrupted_image(self):
        received = []

        def predictor(image):
            received.append(image.copy())

            return self.mask.copy()

        evaluate_corrupted_sample(
            image=self.image,
            target=self.mask,
            image_id="image_1",
            model_name="dummy",
            predictor=predictor,
            corruption="brightness",
            severity="severe",
        )

        self.assertEqual(len(received), 1)
        self.assertLess(received[0].mean(), self.image.mean())

    def test_input_preservation(self):
        image = self.image.copy()
        mask = self.mask.copy()

        evaluate_corrupted_sample(
            image=image,
            target=mask,
            image_id="image_1",
            model_name="dummy",
            predictor=lambda image: self.mask.copy(),
            corruption="gaussian_noise",
            severity="severe",
        )

        np.testing.assert_array_equal(image, self.image)
        np.testing.assert_array_equal(mask, self.mask)

    def test_result_count(self):
        self.assertEqual(len(self.results), 36)

    def test_image_coverage(self):
        self.assertEqual(self.results["image_id"].nunique(), 3)

    def test_condition_coverage(self):
        groups = self.results.groupby(["corruption", "severity"])

        self.assertEqual(len(groups), 12)

        for _, group in groups:
            self.assertEqual(len(group), 3)

    def test_empty_samples(self):
        with self.assertRaises(ValueError):
            evaluate_robustness(
                samples=[],
                model_name="dummy",
                predictor=lambda image: self.mask.copy(),
            )

    def test_valid_results(self):
        validate_robustness_results(self.results, expected_images=3)

    def test_empty_results(self):
        with self.assertRaises(ValueError):
            validate_robustness_results(pd.DataFrame(), expected_images=3)

    def test_duplicate_results(self):
        invalid = pd.concat(
            [self.results, self.results.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_missing_prediction(self):
        invalid = self.results.iloc[1:].copy()

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_missing_condition(self):
        invalid = self.results[
            self.results["corruption"] != "gaussian_noise"
        ].copy()

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_invalid_pixel_counts(self):
        invalid = self.results.copy()
        invalid.loc[0, "tp"] += 1

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_negative_confusion_count(self):
        invalid = self.results.copy()
        invalid.loc[0, "fp"] = -1

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_invalid_reference_counts(self):
        invalid = self.results.copy()
        invalid.loc[0, "positive_pixels"] += 1

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_non_finite_metric(self):
        invalid = self.results.copy()
        invalid.loc[0, "dice"] = np.nan

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_out_of_range_metric(self):
        invalid = self.results.copy()
        invalid.loc[0, "dice"] = 1.5

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_inconsistent_image_ids(self):
        invalid = self.results.copy()
        invalid.loc[0, "image_id"] = "unknown_image"

        with self.assertRaises(ValueError):
            validate_robustness_results(invalid, expected_images=3)

    def test_summary_count(self):
        summary = summarize_robustness_results(self.results)

        self.assertEqual(len(summary), 12)
        self.assertTrue(summary["num_images"].eq(3).all())

    def test_summary_perfect_dice(self):
        summary = summarize_robustness_results(self.results)

        self.assertTrue(summary["macro_dice"].eq(1.0).all())
        self.assertTrue(summary["micro_dice"].eq(1.0).all())
        self.assertTrue(summary["std_dice"].eq(0.0).all())

    def test_summary_confusion_counts(self):
        summary = summarize_robustness_results(self.results)

        self.assertTrue(summary["tp"].eq(768).all())
        self.assertTrue(summary["tn"].eq(2304).all())

    def test_clean_reference_comparison(self):
        summary = pd.DataFrame({
            "model": ["dummy"],
            "macro_dice": [0.6],
            "macro_iou": [0.5],
        })

        reference = pd.DataFrame({
            "model": ["dummy"],
            "macro_dice": [0.8],
            "macro_iou": [0.7],
        })

        result = add_clean_reference(summary, reference)

        self.assertAlmostEqual(result.loc[0, "dice_drop_pp"], 20.0)
        self.assertAlmostEqual(result.loc[0, "iou_drop_pp"], 20.0)
        self.assertAlmostEqual(result.loc[0, "dice_retention_pct"], 75.0)

    def test_improved_corrupted_performance(self):
        summary = pd.DataFrame({
            "model": ["dummy"],
            "macro_dice": [0.9],
            "macro_iou": [0.8],
        })

        reference = pd.DataFrame({
            "model": ["dummy"],
            "macro_dice": [0.8],
            "macro_iou": [0.7],
        })

        result = add_clean_reference(summary, reference)

        self.assertLess(result.loc[0, "dice_drop_pp"], 0.0)
        self.assertGreater(result.loc[0, "dice_retention_pct"], 100.0)

    def test_missing_clean_reference(self):
        summary = summarize_robustness_results(self.results)

        reference = pd.DataFrame({
            "model": ["unknown"],
            "macro_dice": [0.8],
            "macro_iou": [0.7],
        })

        with self.assertRaises(ValueError):
            add_clean_reference(summary, reference)

    def test_duplicate_clean_reference(self):
        summary = summarize_robustness_results(self.results)

        reference = pd.DataFrame({
            "model": ["dummy", "dummy"],
            "macro_dice": [0.8, 0.8],
            "macro_iou": [0.7, 0.7],
        })

        with self.assertRaises(ValueError):
            add_clean_reference(summary, reference)

    def test_zero_clean_reference(self):
        summary = summarize_robustness_results(self.results)

        reference = pd.DataFrame({
            "model": ["dummy"],
            "macro_dice": [0.0],
            "macro_iou": [0.0],
        })

        result = add_clean_reference(summary, reference)

        self.assertTrue(result["dice_retention_pct"].isna().all())
        self.assertTrue(result["iou_retention_pct"].isna().all())


if __name__ == "__main__":
    unittest.main()