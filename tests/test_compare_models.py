"""Tests for comparative segmentation benchmark utilities."""

import tempfile
import unittest

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.compare_models import (
    BENCHMARK_METRICS,
    BENCHMARK_TIMING_COLUMNS,
    MODEL_ORDER,
    build_benchmark_record,
    build_efficiency_comparison,
    build_generalization_comparison,
    build_model_rankings,
    build_stratum_comparison,
    save_benchmark_tables,
)

from src.utils.benchmark_visualization import (
    generate_benchmark_figures,
    get_ordered_results,
    plot_dice_distributions,
    plot_inference_latency,
    plot_metric_comparison,
    plot_precision_recall_comparison,
    plot_quality_latency_tradeoff,
    plot_stratum_comparison,
    plot_validation_test_comparison,
)


def create_summary_fixture() -> pd.DataFrame:
    """Create deterministic synthetic benchmark summary results."""
    records = []

    scores = {
        "Otsu": 0.35,
        "K-means": 0.33,
        "U-Net": 0.72,
        "DeepLabV3+": 0.78,
        "SegFormer": 0.75,
    }

    latencies = {
        "Otsu": 0.25,
        "K-means": 30.0,
        "U-Net": 7.0,
        "DeepLabV3+": 16.0,
        "SegFormer": 9.0,
    }

    for split in ("val", "test"):
        for model in MODEL_ORDER:
            score = scores[model] + (0.02 if split == "val" else 0)

            record = {
                "num_images": 4,
                "tp": 40,
                "tn": 120,
                "fp": 20,
                "fn": 20,
            }

            for metric in BENCHMARK_METRICS:
                record[f"macro_{metric}"] = score
                record[f"micro_{metric}"] = score
                record[f"std_{metric}"] = 0.1

            latency = latencies[model]

            record.update({
                "mean_inference_time_ms": latency,
                "std_inference_time_ms": latency * 0.1,
                "median_inference_time_ms": latency,
                "min_inference_time_ms": latency * 0.8,
                "max_inference_time_ms": latency * 1.2,
            })

            summary = pd.DataFrame([record])

            records.append(build_benchmark_record(model, split, summary))

    return pd.DataFrame(records)


def create_per_image_fixture() -> pd.DataFrame:
    """Create synthetic per-image results covering all four strata."""
    records = []

    for split in ("val", "test"):
        for model in MODEL_ORDER:
            for stratum in range(4):
                tp = 10 + stratum
                fp = 5
                fn = 3
                tn = 100 - tp - fp - fn

                records.append({
                    "split": split,
                    "model": model,
                    "image_id": f"{split}_{stratum}",
                    "stratum": stratum,
                    "positive_ratio": (tp + fn) / 100,
                    "image_pixels": 100,
                    "tp": tp,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "dice": 2 * tp / (2 * tp + fp + fn),
                    "iou": tp / (tp + fp + fn),
                    "precision": tp / (tp + fp),
                    "recall": tp / (tp + fn),
                    "specificity": tn / (tn + fp),
                    "balanced_accuracy": (
                        tp / (tp + fn) + tn / (tn + fp)
                    ) / 2,
                    "inference_time_ms": 5.0,
                })

    return pd.DataFrame(records)


class TestBenchmarkRecord(unittest.TestCase):
    """Test standardized benchmark records."""

    def setUp(self):
        self.summary = create_summary_fixture()

    def test_summary_shape(self):
        self.assertEqual(len(self.summary), 10)

    def test_all_models_present(self):
        self.assertEqual(set(self.summary["model"]), set(MODEL_ORDER))

    def test_resolution(self):
        self.assertTrue(self.summary["image_height"].eq(256).all())
        self.assertTrue(self.summary["image_width"].eq(256).all())

    def test_metric_columns(self):
        for metric in BENCHMARK_METRICS:
            for aggregation in ("macro", "micro", "std"):
                self.assertIn(f"{aggregation}_{metric}", self.summary.columns)

    def test_timing_columns(self):
        for column in BENCHMARK_TIMING_COLUMNS:
            self.assertIn(column, self.summary.columns)

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            build_benchmark_record("Unknown", "test", pd.DataFrame([{}]))

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            build_benchmark_record("U-Net", "unknown", pd.DataFrame([{}]))

    def test_multiple_summary_rows(self):
        with self.assertRaises(ValueError):
            build_benchmark_record("U-Net", "test", pd.DataFrame([{}, {}]))


class TestModelRankings(unittest.TestCase):
    """Test comparative ranking calculations."""

    def setUp(self):
        self.summary = create_summary_fixture()
        self.rankings = build_model_rankings(self.summary)

    def test_row_count(self):
        self.assertEqual(len(self.rankings), 10)

    def test_best_model(self):
        for split in ("val", "test"):
            results = self.rankings.loc[self.rankings["split"].eq(split)]

            self.assertEqual(results.iloc[0]["model"], "DeepLabV3+")

    def test_dice_ranks(self):
        for split in ("val", "test"):
            results = self.rankings.loc[self.rankings["split"].eq(split)]

            self.assertEqual(results["rank_macro_dice"].tolist(), [1, 2, 3, 4, 5])

    def test_cpu_latency_ranking(self):
        results = self.rankings.loc[
            self.rankings["split"].eq("test")
            & self.rankings["device"].eq("cpu")
        ].set_index("model")

        self.assertEqual(results.loc["Otsu", "rank_inference_time"], 1)
        self.assertEqual(results.loc["K-means", "rank_inference_time"], 2)

    def test_gpu_latency_ranking(self):
        results = self.rankings.loc[
            self.rankings["split"].eq("test")
            & self.rankings["device"].eq("cuda")
        ].set_index("model")

        self.assertEqual(results.loc["U-Net", "rank_inference_time"], 1)
        self.assertEqual(results.loc["SegFormer", "rank_inference_time"], 2)
        self.assertEqual(results.loc["DeepLabV3+", "rank_inference_time"], 3)

    def test_input_not_modified(self):
        self.assertNotIn("rank_macro_dice", self.summary.columns)


class TestGeneralizationComparison(unittest.TestCase):
    """Test validation-to-test metric comparisons."""

    def setUp(self):
        self.summary = create_summary_fixture()

    def test_row_count(self):
        results = build_generalization_comparison(self.summary)

        self.assertEqual(len(results), 5)

    def test_delta(self):
        results = build_generalization_comparison(self.summary)

        np.testing.assert_allclose(results["delta_macro_dice"], -0.02)

    def test_percentage_point_delta(self):
        results = build_generalization_comparison(self.summary)

        np.testing.assert_allclose(results["delta_macro_dice_pp"], -2.0)

    def test_missing_model_split(self):
        incomplete = self.summary.iloc[1:].copy()

        with self.assertRaises(ValueError):
            build_generalization_comparison(incomplete)


class TestStratumComparison(unittest.TestCase):
    """Test lesion-size aggregation calculations."""

    def setUp(self):
        self.per_image = create_per_image_fixture()
        self.strata = build_stratum_comparison(self.per_image)

    def test_row_count(self):
        self.assertEqual(len(self.strata), 40)

    def test_stratum_coverage(self):
        counts = self.strata.groupby(["model", "split"])["num_images"].sum()

        self.assertTrue(counts.eq(4).all())

    def test_micro_dice(self):
        row = self.strata.iloc[0]

        expected = 2 * row["tp"] / (2 * row["tp"] + row["fp"] + row["fn"])

        self.assertAlmostEqual(row["micro_dice"], expected)

    def test_micro_iou(self):
        row = self.strata.iloc[0]

        expected = row["tp"] / (row["tp"] + row["fp"] + row["fn"])

        self.assertAlmostEqual(row["micro_iou"], expected)

    def test_relative_area_error(self):
        row = self.strata.iloc[0]

        expected = (row["predicted_pixels"] - row["target_pixels"]) / row["target_pixels"]

        self.assertAlmostEqual(row["global_relative_area_error"], expected)

    def test_oversegmentation_counts(self):
        self.assertTrue(self.strata["oversegmented_images"].eq(1).all())

    def test_undersegmentation_counts(self):
        self.assertTrue(self.strata["undersegmented_images"].eq(0).all())

    def test_missing_column(self):
        incomplete = self.per_image.drop(columns="dice")

        with self.assertRaises(ValueError):
            build_stratum_comparison(incomplete)


class TestEfficiencyComparison(unittest.TestCase):
    """Test inference efficiency calculations."""

    def setUp(self):
        self.summary = create_summary_fixture()

    def test_row_count(self):
        results = build_efficiency_comparison(self.summary)

        self.assertEqual(len(results), 10)

    def test_estimated_throughput(self):
        results = build_efficiency_comparison(self.summary)

        np.testing.assert_allclose(
            results["estimated_images_per_second"],
            1000 / results["mean_inference_time_ms"],
        )

    def test_latency_coefficient_of_variation(self):
        results = build_efficiency_comparison(self.summary)

        np.testing.assert_allclose(results["latency_cv"], 0.1)

    def test_zero_latency(self):
        self.summary.loc[0, "mean_inference_time_ms"] = 0

        with self.assertRaises(ValueError):
            build_efficiency_comparison(self.summary)

    def test_negative_latency(self):
        self.summary.loc[0, "mean_inference_time_ms"] = -1

        with self.assertRaises(ValueError):
            build_efficiency_comparison(self.summary)

    def test_non_finite_latency(self):
        self.summary.loc[0, "mean_inference_time_ms"] = np.nan

        with self.assertRaises(ValueError):
            build_efficiency_comparison(self.summary)


class TestBenchmarkExport(unittest.TestCase):
    """Test benchmark CSV exports."""

    def test_csv_export(self):
        dataframe = pd.DataFrame({"value": [1, 2, 3]})

        with tempfile.TemporaryDirectory() as directory:
            paths = save_benchmark_tables({"example": dataframe}, directory)

            self.assertTrue(paths["example"].is_file())

            reloaded = pd.read_csv(paths["example"])

            pd.testing.assert_frame_equal(dataframe, reloaded)

    def test_empty_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_benchmark_tables({}, directory)

    def test_empty_dataframe(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_benchmark_tables({"empty": pd.DataFrame()}, directory)

    def test_invalid_dataframe(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TypeError):
                save_benchmark_tables({"invalid": [1, 2]}, directory)

    def test_invalid_table_name(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_benchmark_tables({"../invalid": pd.DataFrame({"x": [1]})}, directory)


class TestBenchmarkVisualization(unittest.TestCase):
    """Test comparative benchmark figure generation."""

    @classmethod
    def setUpClass(cls):
        cls.summary = create_summary_fixture()
        cls.per_image = create_per_image_fixture()
        cls.strata = build_stratum_comparison(cls.per_image)
        cls.efficiency = build_efficiency_comparison(cls.summary)

        cls.tables = {
            "benchmark_summary": cls.summary,
            "benchmark_per_image": cls.per_image,
            "stratum_comparison": cls.strata,
            "efficiency_comparison": cls.efficiency,
        }

    def tearDown(self):
        plt.close("all")

    def test_ordered_results(self):
        results = get_ordered_results(self.summary, "test")

        self.assertEqual(results["model"].tolist(), list(MODEL_ORDER))

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            get_ordered_results(self.summary, "unknown")

    def test_duplicate_model(self):
        duplicate = pd.concat([self.summary, self.summary.iloc[[0]]])

        with self.assertRaises(ValueError):
            get_ordered_results(duplicate, "val")

    def test_missing_model(self):
        with self.assertRaises(ValueError):
            get_ordered_results(self.summary.iloc[1:], "val")

    def test_dice_figure(self):
        figure = plot_metric_comparison(self.summary, "macro_dice")

        self.assertEqual(len(figure.axes), 1)
        self.assertEqual(len(figure.axes[0].patches), 5)

    def test_iou_figure(self):
        figure = plot_metric_comparison(self.summary, "macro_iou")

        self.assertEqual(len(figure.axes[0].patches), 5)

    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            plot_metric_comparison(self.summary, "unknown")

    def test_validation_test_figure(self):
        figure = plot_validation_test_comparison(self.summary)

        self.assertEqual(len(figure.axes[0].patches), 10)

    def test_dice_distribution_figure(self):
        figure = plot_dice_distributions(self.per_image)

        self.assertEqual(len(figure.axes), 1)

    def test_stratum_figure(self):
        figure = plot_stratum_comparison(self.strata)

        self.assertEqual(len(figure.axes[0].lines), 5)

    def test_latency_figure(self):
        figure = plot_inference_latency(self.efficiency)

        self.assertEqual(len(figure.axes), 2)
        self.assertEqual(len(figure.axes[0].patches), 2)
        self.assertEqual(len(figure.axes[1].patches), 3)

    def test_quality_latency_figure(self):
        figure = plot_quality_latency_tradeoff(self.efficiency)

        self.assertEqual(len(figure.axes[0].collections), 3)

    def test_precision_recall_figure(self):
        figure = plot_precision_recall_comparison(self.summary)

        self.assertEqual(len(figure.axes[0].patches), 10)

    def test_complete_figure_export(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_benchmark_figures(
                self.tables,
                output_dir=directory,
                dpi=60,
            )

            self.assertEqual(len(paths), 8)

            for path in paths.values():
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
                self.assertEqual(path.suffix, ".png")

    def test_figure_cleanup(self):
        initial_figures = set(plt.get_fignums())

        with tempfile.TemporaryDirectory() as directory:
            generate_benchmark_figures(
                self.tables,
                output_dir=directory,
                dpi=60,
            )

        self.assertEqual(set(plt.get_fignums()), initial_figures)

    def test_invalid_dpi(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generate_benchmark_figures(self.tables, directory, dpi=0)

    def test_invalid_export_split(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generate_benchmark_figures(self.tables, directory, split="unknown")


if __name__ == "__main__":
    unittest.main()