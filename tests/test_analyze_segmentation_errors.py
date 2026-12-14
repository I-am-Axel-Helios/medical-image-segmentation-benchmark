import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tempfile import TemporaryDirectory
from scripts.analyze_segmentation_errors import (
    load_evaluation_results,
    compute_dice_statistics,
    compute_dice_distribution,
    compute_area_statistics,
    compute_pixel_statistics,
    compute_stratum_statistics,
    save_analysis_reports,
)
from src.evaluation.metrics import compute_metrics_from_counts

def create_synthetic_results() -> pd.DataFrame:
    """Create synthetic segmentation results with known error patterns."""
    cases = [
        ("image_0", 0, 20, 80, 0, 0),
        ("image_1", 1, 10, 80, 0, 10),
        ("image_2", 2, 20, 60, 20, 0),
        ("image_3", 3, 0, 80, 0, 20),
    ]

    records = []

    for image_id, stratum, tp, tn, fp, fn in cases:
        metrics = compute_metrics_from_counts(tp, tn, fp, fn)

        record = {
            "image_id": image_id,
            "stratum": stratum,
            "height": 10,
            "width": 10,
            "target_positive_ratio": (tp + fn) / 100,
            "prediction_positive_ratio": (tp + fp) / 100,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }

        record.update(metrics)
        records.append(record)

    return pd.DataFrame(records)

class TestDiceStatistics(unittest.TestCase):
    """Test descriptive Dice statistics."""

    def setUp(self) -> None:
        self.results = create_synthetic_results()

    def test_num_images(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertEqual(statistics["num_images"], 4)

    def test_mean_dice(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["mean_dice"], 7 / 12)

    def test_std_dice(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["std_dice"], np.sqrt(19) / 12)

    def test_minimum_dice(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["min_dice"], 0.0)

    def test_maximum_dice(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["max_dice"], 1.0)

    def test_median_dice(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["median_dice"], 2 / 3)

    def test_first_quartile(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["q1_dice"], 0.5)

    def test_third_quartile(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["q3_dice"], 0.75)

    def test_interquartile_range(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["iqr_dice"], 0.25)

    def test_zero_dice_count(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertEqual(statistics["num_zero_dice"], 1)

    def test_dice_below_020(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertEqual(statistics["num_dice_below_020"], 1)

    def test_dice_below_050(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertEqual(statistics["num_dice_below_050"], 1)

    def test_dice_at_least_070(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertEqual(statistics["num_dice_at_least_070"], 1)

    def test_dice_at_least_080(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertEqual(statistics["num_dice_at_least_080"], 1)

    def test_dice_at_least_090(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertEqual(statistics["num_dice_at_least_090"], 1)

    def test_zero_dice_rate(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["zero_dice_rate"], 0.25)

    def test_dice_below_050_rate(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["dice_below_050_rate"], 0.25)

    def test_dice_at_least_090_rate(self) -> None:
        statistics = compute_dice_statistics(self.results)
        self.assertAlmostEqual(statistics["dice_at_least_090_rate"], 0.25)

class TestDiceDistribution(unittest.TestCase):
    """Test Dice distribution intervals and proportions."""

    def setUp(self) -> None:
        self.results = create_synthetic_results()

    def test_number_of_intervals(self) -> None:
        distribution = compute_dice_distribution(self.results)
        self.assertEqual(len(distribution), 6)

    def test_interval_counts(self) -> None:
        distribution = compute_dice_distribution(self.results)
        self.assertEqual(distribution["count"].tolist(), [1, 0, 2, 0, 0, 1])

    def test_total_count(self) -> None:
        distribution = compute_dice_distribution(self.results)
        self.assertEqual(distribution["count"].sum(), 4)

    def test_interval_proportions(self) -> None:
        distribution = compute_dice_distribution(self.results)
        np.testing.assert_allclose(distribution["proportion"], [0.25, 0.0, 0.5, 0.0, 0.0, 0.25])

    def test_total_proportion(self) -> None:
        distribution = compute_dice_distribution(self.results)
        self.assertAlmostEqual(distribution["proportion"].sum(), 1.0)

    def test_interval_percentages(self) -> None:
        distribution = compute_dice_distribution(self.results)
        np.testing.assert_allclose(distribution["percentage"], [25.0, 0.0, 50.0, 0.0, 0.0, 25.0])

    def test_total_percentage(self) -> None:
        distribution = compute_dice_distribution(self.results)
        self.assertAlmostEqual(distribution["percentage"].sum(), 100.0)

    def test_lower_bounds(self) -> None:
        distribution = compute_dice_distribution(self.results)
        np.testing.assert_allclose(distribution["lower_bound"], [0.0, 0.2, 0.5, 0.7, 0.8, 0.9])

    def test_upper_bounds(self) -> None:
        distribution = compute_dice_distribution(self.results)
        np.testing.assert_allclose(distribution["upper_bound"], [0.2, 0.5, 0.7, 0.8, 0.9, 1.0])

    def test_exact_interval_boundaries(self) -> None:
        results = pd.DataFrame({"dice": [0.0, 0.2, 0.5, 0.7, 0.8, 0.9, 1.0]})
        distribution = compute_dice_distribution(results)
        self.assertEqual(distribution["count"].tolist(), [1, 1, 1, 1, 1, 2])

    def test_perfect_predictions(self) -> None:
        results = pd.DataFrame({"dice": [1.0, 1.0, 1.0]})
        distribution = compute_dice_distribution(results)
        self.assertEqual(distribution["count"].tolist(), [0, 0, 0, 0, 0, 3])

    def test_completely_failed_predictions(self) -> None:
        results = pd.DataFrame({"dice": [0.0, 0.0, 0.0]})
        distribution = compute_dice_distribution(results)
        self.assertEqual(distribution["count"].tolist(), [3, 0, 0, 0, 0, 0])

    def test_no_negative_counts(self) -> None:
        distribution = compute_dice_distribution(self.results)
        self.assertTrue((distribution["count"] >= 0).all())

    def test_single_image(self) -> None:
        results = pd.DataFrame({"dice": [0.85]})
        distribution = compute_dice_distribution(results)
        self.assertEqual(distribution["count"].tolist(), [0, 0, 0, 0, 1, 0])
        self.assertAlmostEqual(distribution["proportion"].sum(), 1.0)

class TestAreaStatistics(unittest.TestCase):
    """Test segmentation area statistics."""

    def setUp(self) -> None:
        self.results = create_synthetic_results()
        self.target_areas = self.results["tp"] + self.results["fn"]
        self.prediction_areas = self.results["tp"] + self.results["fp"]
        self.area_differences = self.prediction_areas - self.target_areas
        self.nonempty_targets = self.target_areas > 0
        self.relative_errors = self.area_differences[self.nonempty_targets] / self.target_areas[self.nonempty_targets]

    def test_number_of_images(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["num_images"], 4)

    def test_nonempty_target_count(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["num_nonempty_targets"], self.nonempty_targets.sum())

    def test_empty_target_count(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["num_empty_targets"], (self.target_areas == 0).sum())

    def test_empty_prediction_count(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["num_empty_predictions"], (self.prediction_areas == 0).sum())

    def test_missed_foreground_count(self) -> None:
        statistics = compute_area_statistics(self.results)
        missed_foregrounds = self.nonempty_targets & (self.prediction_areas == 0)
        self.assertEqual(statistics["num_missed_foregrounds"], missed_foregrounds.sum())

    def test_undersegmentation_count(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["num_undersegmented"], (self.area_differences < 0).sum())

    def test_oversegmentation_count(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["num_oversegmented"], (self.area_differences > 0).sum())

    def test_equal_area_count(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["num_equal_area"], (self.area_differences == 0).sum())

    def test_area_category_consistency(self) -> None:
        statistics = compute_area_statistics(self.results)
        total = statistics["num_undersegmented"] + statistics["num_oversegmented"] + statistics["num_equal_area"]
        self.assertEqual(total, statistics["num_images"])

    def test_undersegmentation_rate(self) -> None:
        statistics = compute_area_statistics(self.results)
        expected = (self.area_differences < 0).mean()
        self.assertAlmostEqual(statistics["undersegmentation_rate"], expected)

    def test_oversegmentation_rate(self) -> None:
        statistics = compute_area_statistics(self.results)
        expected = (self.area_differences > 0).mean()
        self.assertAlmostEqual(statistics["oversegmentation_rate"], expected)

    def test_total_target_area(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["total_target_area"], self.target_areas.sum())

    def test_total_prediction_area(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertEqual(statistics["total_prediction_area"], self.prediction_areas.sum())

    def test_mean_relative_area_error(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertAlmostEqual(statistics["mean_relative_area_error"], self.relative_errors.mean())

    def test_median_relative_area_error(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertAlmostEqual(statistics["median_relative_area_error"], self.relative_errors.median())

    def test_mean_absolute_relative_area_error(self) -> None:
        statistics = compute_area_statistics(self.results)
        expected = self.relative_errors.abs().mean()
        self.assertAlmostEqual(statistics["mean_absolute_relative_area_error"], expected)

    def test_global_relative_area_error(self) -> None:
        statistics = compute_area_statistics(self.results)
        expected = self.area_differences.sum() / self.target_areas.sum()
        self.assertAlmostEqual(statistics["global_relative_area_error"], expected)

    def test_absolute_error_is_nonnegative(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertGreaterEqual(statistics["mean_absolute_relative_area_error"], 0.0)

    def test_absolute_error_dominates_signed_error(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertGreaterEqual(statistics["mean_absolute_relative_area_error"] + 1e-12, abs(statistics["mean_relative_area_error"]))

    def test_all_statistics_are_finite(self) -> None:
        statistics = compute_area_statistics(self.results)
        self.assertTrue(np.isfinite(list(statistics.values())).all())

class TestPixelStatistics(unittest.TestCase):
    """Test global pixel classification statistics."""

    def setUp(self) -> None:
        self.results = create_synthetic_results()
        self.tp = int(self.results["tp"].sum())
        self.tn = int(self.results["tn"].sum())
        self.fp = int(self.results["fp"].sum())
        self.fn = int(self.results["fn"].sum())
        self.total_pixels = self.tp + self.tn + self.fp + self.fn
        self.total_errors = self.fp + self.fn

    def test_true_positive_count(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertEqual(statistics["tp"], self.tp)

    def test_true_negative_count(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertEqual(statistics["tn"], self.tn)

    def test_false_positive_count(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertEqual(statistics["fp"], self.fp)

    def test_false_negative_count(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertEqual(statistics["fn"], self.fn)

    def test_total_pixel_count(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertEqual(statistics["total_pixels"], self.total_pixels)

    def test_correct_pixel_count(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertEqual(statistics["total_correct_pixels"], self.tp + self.tn)

    def test_total_error_count(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertEqual(statistics["total_errors"], self.total_errors)

    def test_pixel_error_rate(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        expected = self.total_errors / self.total_pixels
        self.assertAlmostEqual(statistics["pixel_error_rate"], expected)

    def test_false_positive_share(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        expected = self.fp / self.total_errors
        self.assertAlmostEqual(statistics["false_positive_share"], expected)

    def test_false_negative_share(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        expected = self.fn / self.total_errors
        self.assertAlmostEqual(statistics["false_negative_share"], expected)

    def test_false_negative_positive_ratio(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        expected = self.fn / self.fp
        self.assertAlmostEqual(statistics["fn_fp_ratio"], expected)

    def test_error_share_consistency(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        total_share = statistics["false_positive_share"] + statistics["false_negative_share"]
        self.assertAlmostEqual(total_share, 1.0)

    def test_pixel_count_consistency(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        total = statistics["total_correct_pixels"] + statistics["total_errors"]
        self.assertEqual(total, statistics["total_pixels"])

    def test_accuracy_error_rate_consistency(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        accuracy = statistics["total_correct_pixels"] / statistics["total_pixels"]
        self.assertAlmostEqual(accuracy + statistics["pixel_error_rate"], 1.0)

    def test_error_rate_bounds(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertGreaterEqual(statistics["pixel_error_rate"], 0.0)
        self.assertLessEqual(statistics["pixel_error_rate"], 1.0)

    def test_nonnegative_pixel_counts(self) -> None:
        statistics = compute_pixel_statistics(self.results)

        for key in ("tp", "tn", "fp", "fn", "total_pixels", "total_correct_pixels", "total_errors"):
            with self.subTest(key=key):
                self.assertGreaterEqual(statistics[key], 0)

    def test_all_statistics_are_finite(self) -> None:
        statistics = compute_pixel_statistics(self.results)
        self.assertTrue(np.isfinite(list(statistics.values())).all())

    def test_known_confusion_counts(self) -> None:
        results = pd.DataFrame({
            "tp": [30, 20],
            "tn": [50, 60],
            "fp": [5, 10],
            "fn": [15, 10],
        })

        statistics = compute_pixel_statistics(results)

        self.assertEqual(statistics["total_pixels"], 200)
        self.assertEqual(statistics["total_correct_pixels"], 160)
        self.assertEqual(statistics["total_errors"], 40)
        self.assertAlmostEqual(statistics["pixel_error_rate"], 0.2)
        self.assertAlmostEqual(statistics["false_positive_share"], 0.375)
        self.assertAlmostEqual(statistics["false_negative_share"], 0.625)
        self.assertAlmostEqual(statistics["fn_fp_ratio"], 25 / 15)

class TestStratumStatistics(unittest.TestCase):
    """Test segmentation performance statistics by stratum."""

    def setUp(self) -> None:
        self.results = create_synthetic_results()
        self.statistics = compute_stratum_statistics(self.results)

    def test_number_of_strata(self) -> None:
        self.assertEqual(len(self.statistics), self.results["stratum"].nunique())

    def test_stratum_identifiers(self) -> None:
        expected = sorted(self.results["stratum"].unique())
        self.assertEqual(sorted(self.statistics["stratum"].tolist()), expected)

    def test_total_image_count(self) -> None:
        self.assertEqual(self.statistics["num_images"].sum(), len(self.results))

    def test_image_count_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertEqual(row["num_images"], len(subset))

    def test_macro_dice_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertAlmostEqual(row["macro_dice"], subset["dice"].mean())

    def test_macro_iou_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertAlmostEqual(row["macro_iou"], subset["iou"].mean())

    def test_macro_precision_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertAlmostEqual(row["macro_precision"], subset["precision"].mean())

    def test_macro_recall_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertAlmostEqual(row["macro_recall"], subset["recall"].mean())

    def test_median_dice_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertAlmostEqual(row["median_dice"], subset["dice"].median())

    def test_minimum_dice_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertAlmostEqual(row["min_dice"], subset["dice"].min())

    def test_maximum_dice_per_stratum(self) -> None:
        for _, row in self.statistics.iterrows():
            stratum = row["stratum"]
            subset = self.results[self.results["stratum"] == stratum]

            with self.subTest(stratum=stratum):
                self.assertAlmostEqual(row["max_dice"], subset["dice"].max())

    def test_zero_dice_count(self) -> None:
        expected = (self.results["dice"] == 0).sum()
        self.assertEqual(self.statistics["num_zero_dice"].sum(), expected)

    def test_low_dice_count(self) -> None:
        expected = (self.results["dice"] < 0.5).sum()
        self.assertEqual(self.statistics["num_dice_below_050"].sum(), expected)

    def test_high_dice_count(self) -> None:
        expected = (self.results["dice"] >= 0.9).sum()
        self.assertEqual(self.statistics["num_dice_at_least_090"].sum(), expected)

    def test_undersegmentation_count(self) -> None:
        expected = (self.results["fp"] < self.results["fn"]).sum()
        self.assertEqual(self.statistics["num_undersegmented"].sum(), expected)

    def test_oversegmentation_count(self) -> None:
        expected = (self.results["fp"] > self.results["fn"]).sum()
        self.assertEqual(self.statistics["num_oversegmented"].sum(), expected)

    def test_empty_prediction_count(self) -> None:
        prediction_areas = self.results["tp"] + self.results["fp"]
        expected = (prediction_areas == 0).sum()
        self.assertEqual(self.statistics["num_empty_predictions"].sum(), expected)

    def test_weighted_macro_dice_consistency(self) -> None:
        weighted_dice = np.average(self.statistics["macro_dice"], weights=self.statistics["num_images"])
        self.assertAlmostEqual(weighted_dice, self.results["dice"].mean())

    def test_weighted_macro_iou_consistency(self) -> None:
        weighted_iou = np.average(self.statistics["macro_iou"], weights=self.statistics["num_images"])
        self.assertAlmostEqual(weighted_iou, self.results["iou"].mean())

    def test_dice_order_consistency(self) -> None:
        self.assertTrue((self.statistics["min_dice"] <= self.statistics["median_dice"]).all())
        self.assertTrue((self.statistics["median_dice"] <= self.statistics["max_dice"]).all())
        self.assertTrue((self.statistics["min_dice"] <= self.statistics["macro_dice"]).all())
        self.assertTrue((self.statistics["macro_dice"] <= self.statistics["max_dice"]).all())

    def test_metric_bounds(self) -> None:
        columns = ("macro_dice", "macro_iou", "macro_precision", "macro_recall")

        for column in columns:
            with self.subTest(column=column):
                self.assertTrue(self.statistics[column].between(0.0, 1.0).all())

    def test_all_statistics_are_finite(self) -> None:
        numeric_statistics = self.statistics.select_dtypes(include="number")
        self.assertTrue(np.isfinite(numeric_statistics.to_numpy()).all())

class TestErrorAnalysisEdgeCases(unittest.TestCase):
    """Test segmentation error analysis under edge-case conditions."""

    @staticmethod
    def make_row(tp, tn, fp, fn, stratum=0):
        """Create a synthetic evaluation record from confusion counts."""
        total = tp + tn + fp + fn
        target_area = tp + fn
        prediction_area = tp + fp
        union = tp + fp + fn

        return {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "target_positive_ratio": target_area / total,
            "prediction_positive_ratio": prediction_area / total,
            "dice": 2 * tp / (target_area + prediction_area) if target_area + prediction_area > 0 else 0.0,
            "iou": tp / union if union > 0 else 0.0,
            "precision": tp / prediction_area if prediction_area > 0 else 0.0,
            "recall": tp / target_area if target_area > 0 else 0.0,
            "stratum": stratum,
        }

    # ---------------------------------------------------------
    # Perfect segmentation
    # ---------------------------------------------------------

    def test_perfect_prediction_has_zero_pixel_errors(self):
        results = pd.DataFrame([self.make_row(20, 80, 0, 0)])
        statistics = compute_pixel_statistics(results)

        self.assertEqual(statistics["total_errors"], 0)
        self.assertEqual(statistics["pixel_error_rate"], 0.0)

    def test_perfect_prediction_has_zero_error_shares(self):
        results = pd.DataFrame([self.make_row(20, 80, 0, 0)])
        statistics = compute_pixel_statistics(results)

        self.assertEqual(statistics["false_positive_share"], 0.0)
        self.assertEqual(statistics["false_negative_share"], 0.0)

    def test_perfect_prediction_has_undefined_fn_fp_ratio(self):
        results = pd.DataFrame([self.make_row(20, 80, 0, 0)])
        statistics = compute_pixel_statistics(results)

        self.assertTrue(np.isnan(statistics["fn_fp_ratio"]))

    def test_perfect_prediction_has_zero_area_error(self):
        results = pd.DataFrame([self.make_row(20, 80, 0, 0)])
        statistics = compute_area_statistics(results)

        self.assertEqual(statistics["mean_relative_area_error"], 0.0)
        self.assertEqual(statistics["global_relative_area_error"], 0.0)
        self.assertEqual(statistics["num_equal_area"], 1)

    # ---------------------------------------------------------
    # False-positive and false-negative edge cases
    # ---------------------------------------------------------

    def test_only_false_negatives_produce_infinite_ratio(self):
        results = pd.DataFrame([self.make_row(10, 80, 0, 10)])
        statistics = compute_pixel_statistics(results)

        self.assertTrue(np.isposinf(statistics["fn_fp_ratio"]))

    def test_only_false_negatives_produce_unit_fn_share(self):
        results = pd.DataFrame([self.make_row(10, 80, 0, 10)])
        statistics = compute_pixel_statistics(results)

        self.assertEqual(statistics["false_negative_share"], 1.0)
        self.assertEqual(statistics["false_positive_share"], 0.0)

    def test_only_false_positives_produce_zero_ratio(self):
        results = pd.DataFrame([self.make_row(20, 70, 10, 0)])
        statistics = compute_pixel_statistics(results)

        self.assertEqual(statistics["fn_fp_ratio"], 0.0)

    def test_only_false_positives_produce_unit_fp_share(self):
        results = pd.DataFrame([self.make_row(20, 70, 10, 0)])
        statistics = compute_pixel_statistics(results)

        self.assertEqual(statistics["false_positive_share"], 1.0)
        self.assertEqual(statistics["false_negative_share"], 0.0)

    # ---------------------------------------------------------
    # Empty targets and predictions
    # ---------------------------------------------------------

    def test_empty_target_is_counted_correctly(self):
        results = pd.DataFrame([self.make_row(0, 90, 10, 0)])
        statistics = compute_area_statistics(results)

        self.assertEqual(statistics["num_empty_targets"], 1)
        self.assertEqual(statistics["num_nonempty_targets"], 0)

    def test_empty_target_with_prediction_is_oversegmented(self):
        results = pd.DataFrame([self.make_row(0, 90, 10, 0)])
        statistics = compute_area_statistics(results)

        self.assertEqual(statistics["num_oversegmented"], 1)
        self.assertEqual(statistics["num_undersegmented"], 0)

    def test_all_empty_targets_have_undefined_relative_errors(self):
        results = pd.DataFrame([self.make_row(0, 90, 10, 0)])
        statistics = compute_area_statistics(results)

        keys = [
            "mean_relative_area_error",
            "median_relative_area_error",
            "std_relative_area_error",
            "mean_absolute_relative_area_error",
            "global_relative_area_error",
        ]

        for key in keys:
            with self.subTest(statistic=key):
                self.assertTrue(np.isnan(statistics[key]))

    def test_empty_target_is_excluded_from_mean_relative_error(self):
        results = pd.DataFrame([
            self.make_row(0, 90, 10, 0),
            self.make_row(10, 80, 0, 10),
        ])

        statistics = compute_area_statistics(results)

        self.assertAlmostEqual(statistics["mean_relative_area_error"], -0.5)
        self.assertAlmostEqual(statistics["mean_absolute_relative_area_error"], 0.5)

    def test_empty_target_prediction_contributes_to_global_area_error(self):
        results = pd.DataFrame([
            self.make_row(0, 90, 10, 0),
            self.make_row(10, 80, 0, 10),
        ])

        statistics = compute_area_statistics(results)

        self.assertEqual(statistics["total_target_area"], 20)
        self.assertEqual(statistics["total_prediction_area"], 20)
        self.assertEqual(statistics["global_relative_area_error"], 0.0)

    def test_both_empty_masks_have_equal_area(self):
        results = pd.DataFrame([self.make_row(0, 100, 0, 0)])
        statistics = compute_area_statistics(results)

        self.assertEqual(statistics["num_equal_area"], 1)
        self.assertEqual(statistics["num_empty_targets"], 1)
        self.assertEqual(statistics["num_empty_predictions"], 1)
        self.assertEqual(statistics["num_missed_foregrounds"], 0)

    def test_empty_prediction_has_negative_unit_area_error(self):
        results = pd.DataFrame([self.make_row(0, 80, 0, 20)])
        statistics = compute_area_statistics(results)

        self.assertEqual(statistics["mean_relative_area_error"], -1.0)
        self.assertEqual(statistics["global_relative_area_error"], -1.0)
        self.assertEqual(statistics["num_missed_foregrounds"], 1)

    # ---------------------------------------------------------
    # Single-image statistics
    # ---------------------------------------------------------

    def test_single_image_has_zero_dice_standard_deviation(self):
        results = pd.DataFrame([self.make_row(15, 75, 5, 5)])
        statistics = compute_dice_statistics(results)

        self.assertEqual(statistics["std_dice"], 0.0)

    def test_single_image_has_identical_dice_quartiles(self):
        results = pd.DataFrame([self.make_row(15, 75, 5, 5)])
        statistics = compute_dice_statistics(results)

        self.assertAlmostEqual(statistics["q1_dice"], 0.75)
        self.assertAlmostEqual(statistics["median_dice"], 0.75)
        self.assertAlmostEqual(statistics["q3_dice"], 0.75)
        self.assertEqual(statistics["iqr_dice"], 0.0)

    def test_single_image_has_zero_area_error_standard_deviation(self):
        results = pd.DataFrame([self.make_row(10, 80, 0, 10)])
        statistics = compute_area_statistics(results)

        self.assertEqual(statistics["std_relative_area_error"], 0.0)

    def test_single_image_distribution_counts_exactly_one_image(self):
        results = pd.DataFrame([self.make_row(15, 75, 5, 5)])
        distribution = compute_dice_distribution(results)

        self.assertEqual(distribution["count"].sum(), 1)
        self.assertAlmostEqual(distribution["proportion"].sum(), 1.0)
        self.assertAlmostEqual(distribution["percentage"].sum(), 100.0)

    # ---------------------------------------------------------
    # Equal areas with different spatial overlaps
    # ---------------------------------------------------------

    def test_equal_areas_do_not_imply_perfect_segmentation(self):
        results = pd.DataFrame([self.make_row(10, 70, 10, 10)])

        area_statistics = compute_area_statistics(results)
        dice_statistics = compute_dice_statistics(results)

        self.assertEqual(area_statistics["num_equal_area"], 1)
        self.assertEqual(area_statistics["global_relative_area_error"], 0.0)
        self.assertAlmostEqual(dice_statistics["mean_dice"], 0.5)

    def test_disjoint_equal_areas_can_have_zero_dice(self):
        results = pd.DataFrame([self.make_row(0, 60, 20, 20)])

        area_statistics = compute_area_statistics(results)
        dice_statistics = compute_dice_statistics(results)

        self.assertEqual(area_statistics["num_equal_area"], 1)
        self.assertEqual(area_statistics["mean_absolute_relative_area_error"], 0.0)
        self.assertEqual(dice_statistics["mean_dice"], 0.0)

    # ---------------------------------------------------------
    # Stratum edge cases
    # ---------------------------------------------------------

    def test_missing_strata_are_not_artificially_created(self):
        results = pd.DataFrame([
            self.make_row(20, 80, 0, 0, stratum=0),
            self.make_row(15, 75, 5, 5, stratum=3),
        ])

        statistics = compute_stratum_statistics(results)

        self.assertEqual(statistics["stratum"].tolist(), [0, 3])

    def test_single_image_stratum_has_zero_standard_deviation(self):
        results = pd.DataFrame([
            self.make_row(15, 75, 5, 5, stratum=2),
        ])

        statistics = compute_stratum_statistics(results)

        self.assertEqual(len(statistics), 1)
        self.assertEqual(statistics.iloc[0]["num_images"], 1)
        self.assertEqual(statistics.iloc[0]["std_dice"], 0.0)

    def test_empty_target_stratum_has_undefined_relative_error(self):
        results = pd.DataFrame([
            self.make_row(0, 90, 10, 0, stratum=0),
        ])

        statistics = compute_stratum_statistics(results)

        self.assertTrue(np.isnan(statistics.iloc[0]["mean_relative_area_error"]))
        self.assertTrue(np.isnan(statistics.iloc[0]["global_relative_area_error"]))

class TestErrorAnalysisInputOutput(unittest.TestCase):
    """Test evaluation result loading, validation and report export."""

    def setUp(self):
        """Create isolated input files for each test."""
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        self.root_dir = Path(self.temporary_directory.name)
        self.results_path = self.root_dir / "evaluation.csv"
        self.split_path = self.root_dir / "split.csv"
        self.output_dir = self.root_dir / "reports"

        self.results = pd.DataFrame([
            {
                "image_id": "image_001",
                "height": 10,
                "width": 10,
                "target_positive_ratio": 0.2,
                "prediction_positive_ratio": 0.2,
                "tp": 15,
                "tn": 75,
                "fp": 5,
                "fn": 5,
                "dice": 0.75,
                "iou": 0.6,
                "precision": 0.75,
                "recall": 0.75,
            },
            {
                "image_id": "image_002",
                "height": 10,
                "width": 10,
                "target_positive_ratio": 0.3,
                "prediction_positive_ratio": 0.3,
                "tp": 30,
                "tn": 70,
                "fp": 0,
                "fn": 0,
                "dice": 1.0,
                "iou": 1.0,
                "precision": 1.0,
                "recall": 1.0,
            },
        ])

        self.split = pd.DataFrame({
            "image_id": ["image_001", "image_002"],
            "stratum": [0, 3],
        })

        self.write_inputs()

    def write_inputs(self):
        """Write the current synthetic input DataFrames."""
        self.results.to_csv(self.results_path, index=False)
        self.split.to_csv(self.split_path, index=False)

    def load_results(self):
        """Load the synthetic evaluation results."""
        return load_evaluation_results(self.results_path, self.split_path)

    # ---------------------------------------------------------
    # Valid input loading
    # ---------------------------------------------------------

    def test_valid_results_are_loaded(self):
        results = self.load_results()

        self.assertEqual(len(results), 2)
        self.assertEqual(results["image_id"].nunique(), 2)

    def test_strata_are_added_correctly(self):
        results = self.load_results()

        self.assertEqual(results["stratum"].tolist(), [0, 3])

    def test_merge_uses_image_ids_instead_of_row_positions(self):
        self.split = self.split.iloc[::-1].reset_index(drop=True)
        self.write_inputs()

        results = self.load_results()

        self.assertEqual(results["stratum"].tolist(), [0, 3])

    def test_existing_stratum_column_is_replaced(self):
        self.results["stratum"] = [9, 9]
        self.write_inputs()

        results = self.load_results()

        self.assertEqual(results["stratum"].tolist(), [0, 3])

    def test_loaded_macro_dice_is_correct(self):
        results = self.load_results()

        self.assertAlmostEqual(results["dice"].mean(), 0.875)

    # ---------------------------------------------------------
    # Missing files and columns
    # ---------------------------------------------------------

    def test_missing_results_file_is_rejected(self):
        self.results_path.unlink()

        with self.assertRaises(FileNotFoundError):
            self.load_results()

    def test_missing_split_file_is_rejected(self):
        self.split_path.unlink()

        with self.assertRaises(FileNotFoundError):
            self.load_results()

    def test_empty_results_are_rejected(self):
        self.results = self.results.iloc[:0]
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_missing_evaluation_column_is_rejected(self):
        self.results = self.results.drop(columns="dice")
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_missing_split_column_is_rejected(self):
        self.split = self.split.drop(columns="stratum")
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    # ---------------------------------------------------------
    # Missing values and inconsistent identifiers
    # ---------------------------------------------------------

    def test_missing_metric_value_is_rejected(self):
        self.results.loc[0, "dice"] = np.nan
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_missing_stratum_value_is_rejected(self):
        self.split["stratum"] = [np.nan, 3]
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_duplicate_evaluation_ids_are_rejected(self):
        self.results.loc[1, "image_id"] = "image_001"
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_duplicate_split_ids_are_rejected(self):
        self.split.loc[1, "image_id"] = "image_001"
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_mismatched_image_ids_are_rejected(self):
        self.split.loc[1, "image_id"] = "unknown_image"
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_incomplete_evaluation_is_rejected(self):
        self.results = self.results.iloc[:1]
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    # ---------------------------------------------------------
    # Invalid numerical values
    # ---------------------------------------------------------

    def test_non_numeric_metric_is_rejected(self):
        self.results["dice"] = ["invalid", "1.0"]
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_infinite_metric_is_rejected(self):
        self.results.loc[0, "dice"] = np.inf
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_fractional_pixel_count_is_rejected(self):
        self.results["tp"] = [15.5, 30.0]
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_fractional_image_dimension_is_rejected(self):
        self.results["height"] = [10.5, 10.0]
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_negative_pixel_count_is_rejected(self):
        self.results.loc[0, "fp"] = -5
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_zero_image_dimension_is_rejected(self):
        self.results.loc[0, "height"] = 0
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_metric_above_one_is_rejected(self):
        self.results.loc[0, "dice"] = 1.1
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_negative_metric_is_rejected(self):
        self.results.loc[0, "recall"] = -0.1
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_invalid_positive_ratio_is_rejected(self):
        self.results.loc[0, "target_positive_ratio"] = 1.2
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    def test_inconsistent_pixel_total_is_rejected(self):
        self.results.loc[0, "tn"] = 70
        self.write_inputs()

        with self.assertRaises(ValueError):
            self.load_results()

    # ---------------------------------------------------------
    # Report generation and export
    # ---------------------------------------------------------

    def test_output_directory_is_created(self):
        self.assertFalse(self.output_dir.exists())

        save_analysis_reports(self.load_results(), self.output_dir)

        self.assertTrue(self.output_dir.is_dir())

    def test_nested_output_directory_is_created(self):
        nested_dir = self.output_dir / "unet" / "val"

        save_analysis_reports(self.load_results(), nested_dir)

        self.assertTrue(nested_dir.is_dir())

    def test_exactly_five_reports_are_generated(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)

        self.assertEqual(len(paths), 5)
        self.assertEqual(len(list(self.output_dir.glob("*.csv"))), 5)

    def test_report_names_are_correct(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)

        expected_names = {
            "dice_statistics",
            "dice_distribution",
            "area_statistics",
            "pixel_statistics",
            "stratum_statistics",
        }

        self.assertEqual(set(paths), expected_names)

    def test_returned_report_paths_exist(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)

        for name, path in paths.items():
            with self.subTest(report=name):
                self.assertIsInstance(path, Path)
                self.assertTrue(path.is_file())
                self.assertEqual(path.name, f"{name}.csv")

    def test_all_exported_reports_are_readable(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)

        for name, path in paths.items():
            with self.subTest(report=name):
                report = pd.read_csv(path)

                self.assertFalse(report.empty)

    def test_exported_dice_statistics_are_correct(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)
        report = pd.read_csv(paths["dice_statistics"])

        self.assertEqual(len(report), 1)
        self.assertEqual(report.loc[0, "num_images"], 2)
        self.assertAlmostEqual(report.loc[0, "mean_dice"], 0.875)

    def test_exported_dice_distribution_is_correct(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)
        report = pd.read_csv(paths["dice_distribution"])

        self.assertEqual(len(report), 6)
        self.assertEqual(report["count"].sum(), 2)
        self.assertAlmostEqual(report["proportion"].sum(), 1.0)

    def test_exported_area_statistics_are_correct(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)
        report = pd.read_csv(paths["area_statistics"])

        self.assertEqual(report.loc[0, "total_target_area"], 50)
        self.assertEqual(report.loc[0, "total_prediction_area"], 50)
        self.assertEqual(report.loc[0, "num_equal_area"], 2)

    def test_exported_pixel_statistics_are_correct(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)
        report = pd.read_csv(paths["pixel_statistics"])

        self.assertEqual(report.loc[0, "tp"], 45)
        self.assertEqual(report.loc[0, "tn"], 145)
        self.assertEqual(report.loc[0, "fp"], 5)
        self.assertEqual(report.loc[0, "fn"], 5)
        self.assertEqual(report.loc[0, "total_pixels"], 200)
        self.assertAlmostEqual(report.loc[0, "pixel_error_rate"], 0.05)

    def test_exported_stratum_statistics_are_correct(self):
        paths = save_analysis_reports(self.load_results(), self.output_dir)
        report = pd.read_csv(paths["stratum_statistics"])

        self.assertEqual(report["stratum"].tolist(), [0, 3])
        self.assertEqual(report["num_images"].tolist(), [1, 1])
        np.testing.assert_allclose(report["macro_dice"], [0.75, 1.0])

    def test_existing_reports_can_be_overwritten(self):
        results = self.load_results()

        first_paths = save_analysis_reports(results, self.output_dir)
        second_paths = save_analysis_reports(results, self.output_dir)

        self.assertEqual(first_paths, second_paths)
        self.assertEqual(len(list(self.output_dir.glob("*.csv"))), 5)