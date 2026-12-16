"""Tests for robustness benchmark consolidation."""

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from scripts.compare_robustness import (
    MODELS,
    CORRUPTIONS,
    SEVERITIES,
    validate_results,
    build_model_ranking,
    build_corruption_comparison,
    build_severity_comparison,
    plot_corruption_curves,
    plot_robustness_heatmap,
    plot_severe_comparison,
    plot_quality_retention,
    plot_mean_robustness,
    plot_severity_curves,
)


class TestRobustnessComparison(unittest.TestCase):
    """Validate robustness consolidation and visualization."""

    @classmethod
    def setUpClass(cls):
        """Create a complete synthetic robustness benchmark."""
        prediction_rows = []
        summary_rows = []

        for model_index, model in enumerate(MODELS):
            clean_dice = 0.5 + 0.05 * model_index

            for corruption in CORRUPTIONS:
                for severity_index, severity in enumerate(SEVERITIES):
                    tp = 8000 + 500 * model_index - 500 * severity_index
                    fn = 12000 - tp
                    fp = 2000 + 500 * severity_index
                    tn = 65536 - tp - fn - fp

                    dice = 2 * tp / (2 * tp + fp + fn)

                    for image_index in range(150):
                        prediction_rows.append({
                            "model": model,
                            "corruption": corruption,
                            "severity": severity,
                            "image_id": f"image_{image_index:03d}",
                            "image_pixels": 65536,
                            "tp": tp,
                            "tn": tn,
                            "fp": fp,
                            "fn": fn,
                            "dice": dice,
                        })

                    summary_rows.append({
                        "model": model,
                        "corruption": corruption,
                        "severity": severity,
                        "clean_macro_dice": clean_dice,
                        "macro_dice": dice,
                        "dice_drop_pp": 100 * (clean_dice - dice),
                        "dice_retention_pct": 100 * dice / clean_dice,
                    })

        cls.per_image = pd.DataFrame(prediction_rows)
        cls.summary = pd.DataFrame(summary_rows)

    def test_valid_results(self):
        validate_results(self.per_image, self.summary)

    def test_missing_prediction(self):
        with self.assertRaises(ValueError):
            validate_results(self.per_image.iloc[:-1], self.summary)

    def test_missing_summary(self):
        with self.assertRaises(ValueError):
            validate_results(self.per_image, self.summary.iloc[:-1])

    def test_duplicate_prediction(self):
        data = self.per_image.copy()
        data.iloc[1] = data.iloc[0]

        with self.assertRaises(ValueError):
            validate_results(data, self.summary)

    def test_duplicate_summary(self):
        summary = self.summary.copy()
        summary.iloc[1] = summary.iloc[0]

        with self.assertRaises(ValueError):
            validate_results(self.per_image, summary)

    def test_invalid_resolution(self):
        data = self.per_image.copy()
        data.loc[0, "image_pixels"] = 1024

        with self.assertRaises(ValueError):
            validate_results(data, self.summary)

    def test_invalid_dice(self):
        data = self.per_image.copy()
        data.loc[0, "dice"] = 1.5

        with self.assertRaises(ValueError):
            validate_results(data, self.summary)

    def test_invalid_confusion_counts(self):
        data = self.per_image.copy()
        data.loc[0, "tp"] = -1

        with self.assertRaises(ValueError):
            validate_results(data, self.summary)

    def test_inconsistent_reference_mask(self):
        data = self.per_image.copy()
        data.loc[0, "tp"] += 1
        data.loc[0, "tn"] -= 1

        with self.assertRaises(ValueError):
            validate_results(data, self.summary)

    def test_inconsistent_image_id(self):
        data = self.per_image.copy()
        data.loc[0, "image_id"] = "unexpected_image"

        with self.assertRaises(ValueError):
            validate_results(data, self.summary)

    def test_inconsistent_summary_dice(self):
        summary = self.summary.copy()
        summary.loc[0, "macro_dice"] += 0.1

        with self.assertRaises(ValueError):
            validate_results(self.per_image, summary)

    def test_inconsistent_dice_drop(self):
        summary = self.summary.copy()
        summary.loc[0, "dice_drop_pp"] += 10

        with self.assertRaises(ValueError):
            validate_results(self.per_image, summary)

    def test_inconsistent_retention(self):
        summary = self.summary.copy()
        summary.loc[0, "dice_retention_pct"] += 10

        with self.assertRaises(ValueError):
            validate_results(self.per_image, summary)

    def test_model_ranking(self):
        ranking = build_model_ranking(self.summary)

        self.assertEqual(len(ranking), 5)
        self.assertEqual(ranking.iloc[0]["model"], "SegFormer")
        self.assertEqual(ranking.iloc[0]["rank_corrupted_dice"], 1)

    def test_corruption_comparison(self):
        comparison = build_corruption_comparison(self.summary)

        self.assertEqual(len(comparison), 20)
        self.assertTrue(comparison["mean_corrupted_dice"].between(0, 1).all())

    def test_severity_comparison(self):
        comparison = build_severity_comparison(self.summary)

        self.assertEqual(len(comparison), 15)

        for model in MODELS:
            subset = comparison.loc[comparison["model"] == model].set_index("severity")

            self.assertGreater(subset.loc["mild", "mean_corrupted_dice"], subset.loc["severe", "mean_corrupted_dice"])

    def test_all_figures(self):
        ranking = build_model_ranking(self.summary)
        severity = build_severity_comparison(self.summary)

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)

            plot_corruption_curves(self.summary, output_dir, dpi=50)
            plot_robustness_heatmap(self.summary, output_dir, dpi=50)
            plot_severe_comparison(self.summary, output_dir, dpi=50)
            plot_quality_retention(ranking, output_dir, dpi=50)
            plot_mean_robustness(ranking, output_dir, dpi=50)
            plot_severity_curves(severity, output_dir, dpi=50)

            figures = list(output_dir.glob("*.png"))

            self.assertEqual(len(figures), 6)

            for figure in figures:
                self.assertGreater(figure.stat().st_size, 0)

            self.assertEqual(len(plt.get_fignums()), 0)


if __name__ == "__main__":
    unittest.main()