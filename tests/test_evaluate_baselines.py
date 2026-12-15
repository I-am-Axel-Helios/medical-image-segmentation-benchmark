import unittest
import argparse

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock
from io import StringIO
from contextlib import redirect_stderr, redirect_stdout


import numpy as np
import pandas as pd
import cv2

from src.models.baseline import predict_all_background, predict_all_foreground
from scripts.evaluate_baselines import (
    build_baseline_registry, 
    load_split_dataframe, 
    EXPECTED_SPLIT_SIZES, 
    evaluate_baseline_configuration, 
    evaluate_baseline_configurations, 
    summarize_baseline_results, 
    save_baseline_results, 
    parse_arguments, 
    select_baseline_configurations,
    main,
)
from src.evaluation.metrics import compute_metrics_from_counts

class TestBuildBaselineRegistry(unittest.TestCase):
    """Test the construction and behavior of the baseline registry."""

    def setUp(self):
        """Create a baseline registry and a synthetic RGB image."""
        self.registry = build_baseline_registry(seed=42)
        self.image = np.full((16, 16, 3), 255, dtype=np.uint8)
        self.image[:8, :8] = 0

    def test_registry_type(self):
        """Verify that the registry is a dictionary."""
        self.assertIsInstance(self.registry, dict)

    def test_number_of_configurations(self):
        """Verify that the registry contains eight configurations."""
        self.assertEqual(len(self.registry), 8)

    def test_configuration_names(self):
        """Verify that all expected configuration names are present."""
        expected_names = {
            "all_background",
            "all_foreground",
            "otsu_binary",
            "otsu_inverse",
            "kmeans_brighter",
            "kmeans_darker",
            "kmeans_smaller",
            "kmeans_larger",
        }

        self.assertEqual(set(self.registry), expected_names)

    def test_all_predictors_are_callable(self):
        """Verify that every registered predictor is callable."""
        for name, predictor in self.registry.items():
            with self.subTest(configuration=name):
                self.assertTrue(callable(predictor))

    def test_predictor_output_contract(self):
        """Verify that every predictor returns a valid binary mask."""
        for name, predictor in self.registry.items():
            with self.subTest(configuration=name):
                prediction = predictor(self.image)

                self.assertEqual(prediction.shape, self.image.shape[:2])
                self.assertEqual(prediction.dtype, np.uint8)
                self.assertTrue(np.isin(prediction, [0, 1]).all())

    def test_registry_independence(self):
        """Verify that separate registry instances are independent."""
        another_registry = build_baseline_registry(seed=42)

        self.assertIsNot(self.registry, another_registry)

        another_registry.pop("all_background")

        self.assertIn("all_background", self.registry)
        self.assertEqual(len(self.registry), 8)
        self.assertEqual(len(another_registry), 7)

    def test_kmeans_seed_reproducibility(self):
        """Verify that identical seeds produce identical K-means predictions."""
        another_registry = build_baseline_registry(seed=42)

        for name in self.registry:
            if name.startswith("kmeans_"):
                with self.subTest(configuration=name):
                    first_prediction = self.registry[name](self.image)
                    second_prediction = another_registry[name](self.image)

                    np.testing.assert_array_equal(first_prediction, second_prediction)

class TestLoadSplitDataFrame(unittest.TestCase):
    """Test dataset split loading and metadata validation."""

    def setUp(self):
        """Create a temporary directory and valid synthetic split metadata."""
        self.temp_directory = TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)

        self.splits_dir = Path(self.temp_directory.name)
        self.split = "val"

        self.size_patcher = patch.dict(EXPECTED_SPLIT_SIZES, {"val": 3})
        self.size_patcher.start()
        self.addCleanup(self.size_patcher.stop)

        self.dataframe = pd.DataFrame({
            "image_id": ["image_001", "image_002", "image_003"],
            "image_filename": ["image_001.jpg", "image_002.jpg", "image_003.jpg"],
            "mask_filename": ["image_001.jpg", "image_002.jpg", "image_003.jpg"],
            "image_path": ["images/image_001.jpg", "images/image_002.jpg", "images/image_003.jpg"],
            "mask_path": ["masks/image_001.jpg", "masks/image_002.jpg", "masks/image_003.jpg"],
            "group_id": ["group_001", "group_002", "group_003"],
            "group_size": [1, 1, 1],
            "is_singleton": [True, True, True],
            "positive_ratio": [0.1, 0.2, 0.3],
            "stratum": [0, 1, 2],
            "split": ["val", "val", "val"],
        })

    def write_split(self, dataframe: pd.DataFrame) -> Path:
        """Save synthetic split metadata to a temporary CSV file."""
        split_path = self.splits_dir / f"{self.split}.csv"
        dataframe.to_csv(split_path, index=False)

        return split_path

    def test_valid_split(self):
        """Verify that valid split metadata is loaded correctly."""
        self.write_split(self.dataframe)

        loaded_dataframe = load_split_dataframe(self.split, self.splits_dir)

        pd.testing.assert_frame_equal(loaded_dataframe, self.dataframe)

    def test_invalid_split_name(self):
        """Verify that an unsupported split name raises an exception."""
        with self.assertRaisesRegex(ValueError, "Invalid split"):
            load_split_dataframe("unknown", self.splits_dir)

    def test_missing_split_file(self):
        """Verify that a missing split file raises an exception."""
        with self.assertRaisesRegex(FileNotFoundError, "Split file not found"):
            load_split_dataframe(self.split, self.splits_dir)

    def test_missing_required_column(self):
        """Verify that missing required columns are rejected."""
        invalid_dataframe = self.dataframe.drop(columns=["image_id"])
        self.write_split(invalid_dataframe)

        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            load_split_dataframe(self.split, self.splits_dir)

    def test_missing_values(self):
        """Verify that missing metadata values are rejected."""
        invalid_dataframe = self.dataframe.copy()
        invalid_dataframe.loc[0, "image_id"] = None
        self.write_split(invalid_dataframe)

        with self.assertRaisesRegex(ValueError, "Missing values detected"):
            load_split_dataframe(self.split, self.splits_dir)

    def test_duplicate_image_ids(self):
        """Verify that duplicate image identifiers are rejected."""
        invalid_dataframe = self.dataframe.copy()
        invalid_dataframe.loc[1, "image_id"] = invalid_dataframe.loc[0, "image_id"]
        self.write_split(invalid_dataframe)

        with self.assertRaisesRegex(ValueError, "Duplicate image IDs detected"):
            load_split_dataframe(self.split, self.splits_dir)

    def test_duplicate_image_paths(self):
        """Verify that duplicate image paths are rejected."""
        invalid_dataframe = self.dataframe.copy()
        invalid_dataframe.loc[1, "image_path"] = invalid_dataframe.loc[0, "image_path"]
        self.write_split(invalid_dataframe)

        with self.assertRaisesRegex(ValueError, "Duplicate image paths detected"):
            load_split_dataframe(self.split, self.splits_dir)

    def test_inconsistent_split_labels(self):
        """Verify that inconsistent split labels are rejected."""
        invalid_dataframe = self.dataframe.copy()
        invalid_dataframe.loc[0, "split"] = "train"
        self.write_split(invalid_dataframe)

        with self.assertRaisesRegex(ValueError, "Inconsistent split labels"):
            load_split_dataframe(self.split, self.splits_dir)

    def test_invalid_split_size(self):
        """Verify that an unexpected number of images is rejected."""
        invalid_dataframe = self.dataframe.iloc[:2].copy()
        self.write_split(invalid_dataframe)

        with self.assertRaisesRegex(ValueError, "Invalid split size"):
            load_split_dataframe(self.split, self.splits_dir)

    def test_empty_split(self):
        """Verify that a split containing no images is rejected."""
        empty_dataframe = self.dataframe.iloc[:0].copy()
        self.write_split(empty_dataframe)

        with self.assertRaisesRegex(ValueError, "Invalid split size"):
            load_split_dataframe(self.split, self.splits_dir)

class TestEvaluateBaselineConfiguration(unittest.TestCase):
    """Test per-image evaluation of a baseline configuration."""

    def setUp(self):
        """Create synthetic images, masks and associated metadata."""
        self.temp_directory = TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)

        self.project_root = Path(self.temp_directory.name)

        self.images_dir = self.project_root / "images"
        self.masks_dir = self.project_root / "masks"

        self.images_dir.mkdir()
        self.masks_dir.mkdir()

        image_1 = np.full((4, 4, 3), 100, dtype=np.uint8)
        image_2 = np.full((4, 4, 3), 200, dtype=np.uint8)

        mask_1 = np.zeros((4, 4), dtype=np.uint8)
        mask_1[1:3, 1:3] = 255

        mask_2 = np.zeros((4, 4), dtype=np.uint8)
        mask_2[:, :2] = 255

        self.assertTrue(cv2.imwrite(str(self.images_dir / "image_001.png"), image_1))
        self.assertTrue(cv2.imwrite(str(self.images_dir / "image_002.png"), image_2))
        self.assertTrue(cv2.imwrite(str(self.masks_dir / "image_001.png"), mask_1))
        self.assertTrue(cv2.imwrite(str(self.masks_dir / "image_002.png"), mask_2))

        self.dataframe = pd.DataFrame({
            "image_id": ["image_001", "image_002"],
            "image_path": ["images/image_001.png", "images/image_002.png"],
            "mask_path": ["masks/image_001.png", "masks/image_002.png"],
            "group_id": ["group_001", "group_002"],
            "split": ["val", "val"],
            "stratum": [2, 3],
            "positive_ratio": [0.25, 0.50],
        })

    def evaluate(self, configuration="all_background", predictor=predict_all_background, image_size=None) -> pd.DataFrame:
        """Evaluate a predictor on the synthetic dataset."""
        return evaluate_baseline_configuration(configuration, predictor, self.dataframe, self.project_root, image_size=image_size)

    def test_output_shape(self):
        """Verify that the output contains one row per image and 20 columns."""
        results = self.evaluate()

        self.assertEqual(results.shape, (2, 20))

    def test_output_columns(self):
        """Verify that all expected result columns are present."""
        results = self.evaluate()

        expected_columns = [
            "configuration", "image_id", "group_id", "split",
            "stratum", "positive_ratio", "image_pixels",
            "tp", "tn", "fp", "fn",
            "accuracy", "precision", "recall", "specificity",
            "balanced_accuracy", "dice", "iou", "f1_score",
            "inference_time_ms",
        ]

        self.assertEqual(list(results.columns), expected_columns)

    def test_configuration_name(self):
        """Verify that the configuration name is preserved."""
        results = self.evaluate()

        self.assertTrue(results["configuration"].eq("all_background").all())

    def test_metadata_preservation(self):
        """Verify that image metadata is preserved in the results."""
        results = self.evaluate()

        metadata_columns = ["image_id", "group_id", "split", "stratum", "positive_ratio"]

        pd.testing.assert_frame_equal(results[metadata_columns], self.dataframe[metadata_columns])

    def test_image_pixel_counts(self):
        """Verify that image pixel counts match the mask dimensions."""
        results = self.evaluate()

        self.assertEqual(results["image_pixels"].tolist(), [16, 16])

    def test_all_background_metrics(self):
        """Verify the exact metrics of the all-background predictor."""
        results = self.evaluate()

        expected_values = {
            "tp": [0, 0],
            "tn": [12, 8],
            "fp": [0, 0],
            "fn": [4, 8],
            "accuracy": [0.75, 0.50],
            "precision": [0.0, 0.0],
            "recall": [0.0, 0.0],
            "specificity": [1.0, 1.0],
            "balanced_accuracy": [0.50, 0.50],
            "dice": [0.0, 0.0],
            "iou": [0.0, 0.0],
            "f1_score": [0.0, 0.0],
        }

        for metric, expected in expected_values.items():
            with self.subTest(metric=metric):
                np.testing.assert_allclose(results[metric].to_numpy(), expected)

    def test_all_foreground_metrics(self):
        """Verify the exact metrics of the all-foreground predictor."""
        results = self.evaluate("all_foreground", predict_all_foreground)

        expected_values = {
            "tp": [4, 8],
            "tn": [0, 0],
            "fp": [12, 8],
            "fn": [0, 0],
            "accuracy": [0.25, 0.50],
            "precision": [0.25, 0.50],
            "recall": [1.0, 1.0],
            "specificity": [0.0, 0.0],
            "balanced_accuracy": [0.50, 0.50],
            "dice": [0.40, 2 / 3],
            "iou": [0.25, 0.50],
            "f1_score": [0.40, 2 / 3],
        }

        for metric, expected in expected_values.items():
            with self.subTest(metric=metric):
                np.testing.assert_allclose(results[metric].to_numpy(), expected)

    def test_inference_times(self):
        """Verify that inference times are finite and non-negative."""
        results = self.evaluate()

        inference_times = results["inference_time_ms"].to_numpy()

        self.assertTrue(np.isfinite(inference_times).all())
        self.assertTrue((inference_times >= 0).all())

    def test_predictor_call_count(self):
        """Verify that the predictor is called exactly once per image."""
        predictor = Mock(side_effect=predict_all_background)

        self.evaluate("mock_background", predictor)

        self.assertEqual(predictor.call_count, len(self.dataframe))

    def test_missing_image(self):
        """Verify that missing image errors are propagated."""
        self.dataframe.loc[0, "image_path"] = "images/missing.png"

        with self.assertRaisesRegex(ValueError, "Unable to load image"):
            self.evaluate()

    def test_missing_mask(self):
        """Verify that missing mask errors are propagated."""
        self.dataframe.loc[0, "mask_path"] = "masks/missing.png"

        with self.assertRaisesRegex(ValueError, "Unable to load mask"):
            self.evaluate()

    def test_empty_dataframe(self):
        """Verify that an empty dataset split is rejected."""
        empty_dataframe = self.dataframe.iloc[:0].copy()

        with self.assertRaisesRegex(ValueError, "Cannot evaluate an empty dataset split"):
            evaluate_baseline_configuration("all_background", predict_all_background, empty_dataframe, self.project_root)

    def test_resized_image_pixel_counts(self):
        """Verify pixel counts after resizing to a square resolution."""
        results = self.evaluate(image_size=(8, 8))

        self.assertEqual(results["image_pixels"].tolist(), [64, 64])

    def test_rectangular_image_pixel_counts(self):
        """Verify pixel counts after resizing to a rectangular resolution."""
        results = self.evaluate(image_size=(8, 12))

        self.assertEqual(results["image_pixels"].tolist(), [96, 96])

    def test_resized_predictor_input_shape(self):
        """Verify that the predictor receives resized RGB images."""
        predictor = Mock(side_effect=predict_all_background)

        self.evaluate("mock_background", predictor, image_size=(8, 12))

        self.assertEqual(predictor.call_count, len(self.dataframe))

        for call in predictor.call_args_list:
            image = call.args[0]

            self.assertEqual(image.shape, (8, 12, 3))
            self.assertEqual(image.dtype, np.uint8)

    def test_resized_confusion_counts(self):
        """Verify that confusion counts match the resized image area."""
        results = self.evaluate(image_size=(8, 12))

        total_pixels = results[["tp", "tn", "fp", "fn"]].sum(axis=1)

        np.testing.assert_array_equal(total_pixels.to_numpy(), np.array([96, 96]))

    def test_resized_all_background_metrics(self):
        """Verify exact all-background metrics after integer upscaling."""
        results = self.evaluate(image_size=(8, 8))

        self.assertEqual(results["tp"].tolist(), [0, 0])
        self.assertEqual(results["fp"].tolist(), [0, 0])
        self.assertEqual(results["tn"].tolist(), [48, 32])
        self.assertEqual(results["fn"].tolist(), [16, 32])

        np.testing.assert_allclose(results["accuracy"].to_numpy(), [0.75, 0.50])
        np.testing.assert_allclose(results["dice"].to_numpy(), [0.0, 0.0])

    def test_original_resolution_preserved(self):
        """Verify that omitting the target size preserves native resolution."""
        default_results = self.evaluate()
        explicit_results = self.evaluate(image_size=None)

        columns = [column for column in default_results.columns if column != "inference_time_ms"]

        pd.testing.assert_frame_equal(default_results[columns], explicit_results[columns])

class TestEvaluateBaselineConfigurations(unittest.TestCase):
    """Test the orchestration of multiple baseline configurations."""

    def setUp(self):
        """Create a synthetic registry and per-image evaluation results."""
        self.registry = {
            "configuration_a": Mock(),
            "configuration_b": Mock(),
            "configuration_c": Mock(),
        }

        self.split_dataframe = pd.DataFrame({
            "image_id": ["image_001", "image_002"],
            "group_id": ["group_001", "group_002"],
            "split": ["val", "val"],
            "stratum": [2, 3],
            "positive_ratio": [0.25, 0.50],
        })

        self.expected_columns = [
            "configuration", "image_id", "group_id", "split",
            "stratum", "positive_ratio", "image_pixels",
            "tp", "tn", "fp", "fn",
            "accuracy", "precision", "recall", "specificity",
            "balanced_accuracy", "dice", "iou", "f1_score",
            "inference_time_ms",
        ]

        self.configuration_results = {
            "configuration_a": self.build_results("configuration_a", 0.20),
            "configuration_b": self.build_results("configuration_b", 0.50),
            "configuration_c": self.build_results("configuration_c", 0.80),
        }

    def build_results(self, configuration: str, dice: float) -> pd.DataFrame:
        """Create synthetic per-image results for a configuration."""
        results = self.split_dataframe.copy()

        results["configuration"] = configuration
        results["image_pixels"] = 16

        for column in ["tp", "tn", "fp", "fn"]:
            results[column] = 0

        for column in ["accuracy", "precision", "recall", "specificity", "balanced_accuracy", "iou", "f1_score"]:
            results[column] = 0.0

        results["dice"] = dice
        results["inference_time_ms"] = 1.0

        return results[self.expected_columns]

    def mock_evaluation(self, configuration, predictor, dataframe, image_size=None) -> pd.DataFrame:
        """Return predefined results for the requested configuration."""
        return self.configuration_results[configuration].copy()

    def evaluate(self, registry=None, image_size=None) -> pd.DataFrame:
        """Evaluate configurations using simulated individual results."""
        selected_registry = self.registry if registry is None else registry

        with patch("scripts.evaluate_baselines.evaluate_baseline_configuration", side_effect=self.mock_evaluation):
            return evaluate_baseline_configurations(selected_registry, self.split_dataframe, image_size=image_size)

    def test_output_shape(self):
        """Verify that the output contains one row per configuration-image pair."""
        results = self.evaluate()

        expected_rows = len(self.registry) * len(self.split_dataframe)

        self.assertEqual(results.shape, (expected_rows, 20))

    def test_output_columns(self):
        """Verify that concatenation preserves the expected columns."""
        results = self.evaluate()

        self.assertEqual(list(results.columns), self.expected_columns)

    def test_configuration_names(self):
        """Verify that every requested configuration appears in the results."""
        results = self.evaluate()

        self.assertEqual(set(results["configuration"]), set(self.registry))

    def test_image_coverage(self):
        """Verify that every configuration covers all dataset images."""
        results = self.evaluate()

        expected_image_ids = set(self.split_dataframe["image_id"])

        for configuration in self.registry:
            with self.subTest(configuration=configuration):
                configuration_results = results[results["configuration"] == configuration]

                self.assertEqual(set(configuration_results["image_id"]), expected_image_ids)
                self.assertEqual(len(configuration_results), len(self.split_dataframe))

    def test_unique_configuration_image_pairs(self):
        """Verify that configuration-image pairs are unique."""
        results = self.evaluate()

        duplicate_count = results.duplicated(subset=["configuration", "image_id"]).sum()

        self.assertEqual(duplicate_count, 0)

    def test_metric_preservation(self):
        """Verify that individual evaluation results are preserved."""
        results = self.evaluate()

        for configuration, expected in self.configuration_results.items():
            with self.subTest(configuration=configuration):
                actual = results[results["configuration"] == configuration].reset_index(drop=True)

                pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True))

    def test_index_reset(self):
        """Verify that concatenation produces continuous and unique indices."""
        results = self.evaluate()

        self.assertEqual(results.index.tolist(), list(range(len(results))))
        self.assertTrue(results.index.is_unique)

    def test_configuration_order(self):
        """Verify that configuration order follows registry insertion order."""
        results = self.evaluate()

        self.assertEqual(results["configuration"].unique().tolist(), list(self.registry))

    def test_single_configuration(self):
        """Verify that evaluation works with a single configuration."""
        registry = {"configuration_b": self.registry["configuration_b"]}

        results = self.evaluate(registry)

        self.assertEqual(results.shape, (2, 20))
        self.assertTrue(results["configuration"].eq("configuration_b").all())

    def test_evaluation_calls(self):
        """Verify that each configuration is evaluated exactly once."""
        with patch("scripts.evaluate_baselines.evaluate_baseline_configuration", side_effect=self.mock_evaluation) as mocked_evaluation:
            evaluate_baseline_configurations(self.registry, self.split_dataframe)

        self.assertEqual(mocked_evaluation.call_count, len(self.registry))

        for actual_call, (configuration, predictor) in zip(mocked_evaluation.call_args_list, self.registry.items()):
            with self.subTest(configuration=configuration):
                arguments = actual_call.args

                self.assertEqual(arguments[0], configuration)
                self.assertIs(arguments[1], predictor)
                self.assertIs(arguments[2], self.split_dataframe)
                self.assertIsNone(actual_call.kwargs["image_size"])

    def test_empty_registry(self):
        """Verify that an empty baseline registry is rejected."""
        with self.assertRaisesRegex(ValueError, "The baseline registry cannot be empty"):
            evaluate_baseline_configurations({}, self.split_dataframe)

    def test_empty_dataframe(self):
        """Verify that an empty dataset split is rejected."""
        empty_dataframe = self.split_dataframe.iloc[:0].copy()

        with self.assertRaisesRegex(ValueError, "The split Dataframe cannot be empty"):
            evaluate_baseline_configurations(self.registry, empty_dataframe)

class TestSummarizeBaselineResults(unittest.TestCase):
    """Test the aggregation of per-image results by baseline configuration."""

    def setUp(self):
        """Create interleaved evaluation results for two configurations."""
        self.results = pd.DataFrame([
            self.build_result("configuration_b", "image_001", 40, 40, 10, 10, 10.0),
            self.build_result("configuration_a", "image_001", 25, 25, 25, 25, 5.0),
            self.build_result("configuration_b", "image_002", 600, 1000, 100, 300, 30.0),
            self.build_result("configuration_a", "image_002", 450, 650, 450, 450, 15.0),
        ])

        self.expected_metric_names = [
            "accuracy", "precision", "recall", "specificity",
            "balanced_accuracy", "dice", "iou", "f1_score",
        ]

    def build_result(self, configuration: str, image_id: str, tp: int, tn: int, fp: int, fn: int, inference_time_ms: float) -> dict:
        """Create a synthetic evaluation result with consistent metrics."""
        counts = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
        metrics = compute_metrics_from_counts(**counts)

        return {
            "configuration": configuration,
            "image_id": image_id,
            **counts,
            **metrics,
            "inference_time_ms": inference_time_ms,
        }

    def test_summary_shape(self):
        """Verify that the summary contains one row per configuration."""
        summary = summarize_baseline_results(self.results)

        self.assertEqual(summary.shape, (2, 35))

    def test_summary_columns(self):
        """Verify that all expected aggregated indicators are present."""
        summary = summarize_baseline_results(self.results)

        expected_columns = {"configuration", "num_images", "tp", "tn", "fp", "fn"}

        for metric in self.expected_metric_names:
            expected_columns.update([f"macro_{metric}", f"std_{metric}", f"micro_{metric}"])

        expected_columns.update([
            "mean_inference_time_ms",
            "std_inference_time_ms",
            "median_inference_time_ms",
            "min_inference_time_ms",
            "max_inference_time_ms",
        ])

        self.assertEqual(set(summary.columns), expected_columns)

    def test_configuration_names(self):
        """Verify that all configuration names are preserved."""
        summary = summarize_baseline_results(self.results)

        self.assertEqual(set(summary["configuration"]), {"configuration_a", "configuration_b"})

    def test_configuration_order(self):
        """Verify that configurations retain their first appearance order."""
        summary = summarize_baseline_results(self.results)

        self.assertEqual(summary["configuration"].tolist(), ["configuration_b", "configuration_a"])

    def test_number_of_images(self):
        """Verify that each configuration has the correct image count."""
        summary = summarize_baseline_results(self.results)

        self.assertTrue(summary["num_images"].eq(2).all())

    def test_confusion_counts(self):
        """Verify that confusion counts are aggregated independently."""
        summary = summarize_baseline_results(self.results).set_index("configuration")

        expected_counts = {
            "configuration_b": {"tp": 640, "tn": 1040, "fp": 110, "fn": 310},
            "configuration_a": {"tp": 475, "tn": 675, "fp": 475, "fn": 475},
        }

        for configuration, counts in expected_counts.items():
            for name, expected in counts.items():
                with self.subTest(configuration=configuration, count=name):
                    self.assertEqual(summary.loc[configuration, name], expected)

    def test_macro_dice(self):
        """Verify that macro Dice is calculated separately for each configuration."""
        summary = summarize_baseline_results(self.results).set_index("configuration")

        self.assertAlmostEqual(summary.loc["configuration_b", "macro_dice"], 0.775)
        self.assertAlmostEqual(summary.loc["configuration_a", "macro_dice"], 0.5)

    def test_micro_dice(self):
        """Verify that micro Dice uses configuration-specific confusion counts."""
        summary = summarize_baseline_results(self.results).set_index("configuration")

        self.assertAlmostEqual(summary.loc["configuration_b", "micro_dice"], 1280 / 1700)
        self.assertAlmostEqual(summary.loc["configuration_a", "micro_dice"], 0.5)

    def test_dice_standard_deviation(self):
        """Verify that Dice variability is calculated independently."""
        summary = summarize_baseline_results(self.results).set_index("configuration")

        self.assertAlmostEqual(summary.loc["configuration_b", "std_dice"], 0.025)
        self.assertAlmostEqual(summary.loc["configuration_a", "std_dice"], 0.0)

    def test_inference_time_statistics(self):
        """Verify that inference time statistics are configuration-specific."""
        summary = summarize_baseline_results(self.results).set_index("configuration")

        expected_statistics = {
            "configuration_b": [20.0, 10.0, 20.0, 10.0, 30.0],
            "configuration_a": [10.0, 5.0, 10.0, 5.0, 15.0],
        }

        columns = [
            "mean_inference_time_ms",
            "std_inference_time_ms",
            "median_inference_time_ms",
            "min_inference_time_ms",
            "max_inference_time_ms",
        ]

        for configuration, values in expected_statistics.items():
            for column, expected in zip(columns, values):
                with self.subTest(configuration=configuration, statistic=column):
                    self.assertAlmostEqual(summary.loc[configuration, column], expected)

    def test_single_configuration(self):
        """Verify that summarization works with a single configuration."""
        results = self.results[self.results["configuration"] == "configuration_a"]

        summary = summarize_baseline_results(results)

        self.assertEqual(summary.shape, (1, 35))
        self.assertEqual(summary.iloc[0]["configuration"], "configuration_a")
        self.assertAlmostEqual(summary.iloc[0]["macro_dice"], 0.5)

    def test_input_dataframe_unchanged(self):
        """Verify that summarization does not modify the input DataFrame."""
        original_results = self.results.copy(deep=True)

        summarize_baseline_results(self.results)

        pd.testing.assert_frame_equal(self.results, original_results)

    def test_empty_results(self):
        """Verify that empty evaluation results are rejected."""
        with self.assertRaisesRegex(ValueError, "Cannot summarize empty baseline results"):
            summarize_baseline_results(pd.DataFrame())

    def test_missing_configuration_column(self):
        """Verify that a missing configuration column is rejected."""
        results = self.results.drop(columns=["configuration"])

        with self.assertRaisesRegex(ValueError, "Missing configuration column in baseline results"):
            summarize_baseline_results(results)

class TestSaveBaselineResults(unittest.TestCase):
    """Test the persistence of individual and aggregated baseline results."""

    def setUp(self):
        """Create synthetic results and an isolated output directory."""
        self.temp_directory = TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)

        self.output_directory = Path(self.temp_directory.name) / "results" / "baselines"

        self.results = pd.DataFrame({
            "configuration": ["otsu_binary", "otsu_binary"],
            "image_id": ["image_001", "image_002"],
            "dice": [0.8, 0.6],
            "iou": [2 / 3, 3 / 7],
            "inference_time_ms": [10.0, 20.0],
        })

        self.summary = pd.DataFrame({
            "configuration": ["otsu_binary"],
            "num_images": [2],
            "macro_dice": [0.7],
            "macro_iou": [(2 / 3 + 3 / 7) / 2],
            "mean_inference_time_ms": [15.0],
        })

    def test_output_directory_creation(self):
        """Verify that missing output directories are created recursively."""
        self.assertFalse(self.output_directory.exists())

        save_baseline_results(self.results, self.summary, self.output_directory, "val")

        self.assertTrue(self.output_directory.is_dir())

    def test_files_created(self):
        """Verify that both CSV files are created."""
        results_path, summary_path = save_baseline_results(self.results, self.summary, self.output_directory, "val")

        self.assertTrue(results_path.is_file())
        self.assertTrue(summary_path.is_file())

    def test_file_names(self):
        """Verify that filenames follow the expected naming convention."""
        results_path, summary_path = save_baseline_results(self.results, self.summary, self.output_directory, "val")

        self.assertEqual(results_path.name, "val_per_image.csv")
        self.assertEqual(summary_path.name, "val_summary.csv")

    def test_returned_paths(self):
        """Verify that the function returns the expected Path objects."""
        results_path, summary_path = save_baseline_results(self.results, self.summary, self.output_directory, "val")

        self.assertIsInstance(results_path, Path)
        self.assertIsInstance(summary_path, Path)

        self.assertEqual(results_path, self.output_directory / "val_per_image.csv")
        self.assertEqual(summary_path, self.output_directory / "val_summary.csv")

    def test_results_round_trip(self):
        """Verify that individual results are preserved after CSV export."""
        results_path, _ = save_baseline_results(self.results, self.summary, self.output_directory, "val")

        reloaded_results = pd.read_csv(results_path)

        pd.testing.assert_frame_equal(reloaded_results, self.results, check_exact=False, rtol=1e-12, atol=1e-12)

    def test_summary_round_trip(self):
        """Verify that aggregated results are preserved after CSV export."""
        _, summary_path = save_baseline_results(self.results, self.summary, self.output_directory, "val")

        reloaded_summary = pd.read_csv(summary_path)

        pd.testing.assert_frame_equal(reloaded_summary, self.summary, check_exact=False, rtol=1e-12, atol=1e-12)

    def test_index_not_exported(self):
        """Verify that DataFrame indices are not exported as CSV columns."""
        results = self.results.copy()
        summary = self.summary.copy()

        results.index = [10, 20]
        summary.index = [50]

        results_path, summary_path = save_baseline_results(results, summary, self.output_directory, "val")

        reloaded_results = pd.read_csv(results_path)
        reloaded_summary = pd.read_csv(summary_path)

        self.assertEqual(reloaded_results.columns.tolist(), results.columns.tolist())
        self.assertEqual(reloaded_summary.columns.tolist(), summary.columns.tolist())

    def test_existing_output_directory(self):
        """Verify that saving works when the output directory already exists."""
        self.output_directory.mkdir(parents=True)

        results_path, summary_path = save_baseline_results(self.results, self.summary, self.output_directory, "val")

        self.assertTrue(results_path.is_file())
        self.assertTrue(summary_path.is_file())

    def test_string_output_directory(self):
        """Verify that string paths are accepted."""
        results_path, summary_path = save_baseline_results(self.results, self.summary, str(self.output_directory), "val")

        self.assertTrue(results_path.is_file())
        self.assertTrue(summary_path.is_file())

    def test_all_valid_splits(self):
        """Verify that each valid split produces distinct output filenames."""
        for split in ["train", "val", "test"]:
            with self.subTest(split=split):
                results_path, summary_path = save_baseline_results(self.results, self.summary, self.output_directory, split)

                self.assertEqual(results_path.name, f"{split}_per_image.csv")
                self.assertEqual(summary_path.name, f"{split}_summary.csv")
                self.assertTrue(results_path.is_file())
                self.assertTrue(summary_path.is_file())

        self.assertEqual(len(list(self.output_directory.glob("*.csv"))), 6)

    def test_existing_files_overwritten(self):
        """Verify that saving again replaces previous results."""
        save_baseline_results(self.results, self.summary, self.output_directory, "val")

        updated_results = self.results.copy()
        updated_summary = self.summary.copy()

        updated_results["dice"] = [0.9, 0.7]
        updated_results["iou"] = [9 / 11, 7 / 13]
        updated_summary["macro_dice"] = 0.8
        updated_summary["macro_iou"] = (9 / 11 + 7 / 13) / 2

        results_path, summary_path = save_baseline_results(updated_results, updated_summary, self.output_directory, "val")

        pd.testing.assert_frame_equal(pd.read_csv(results_path), updated_results, check_exact=False, rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(pd.read_csv(summary_path), updated_summary, check_exact=False, rtol=1e-12, atol=1e-12)

    def test_empty_results(self):
        """Verify that empty individual results are rejected."""
        with self.assertRaisesRegex(ValueError, "Cannot save empty baseline results"):
            save_baseline_results(pd.DataFrame(), self.summary, self.output_directory, "val")

        self.assertFalse(self.output_directory.exists())

    def test_empty_summary(self):
        """Verify that an empty summary is rejected."""
        with self.assertRaisesRegex(ValueError, "Cannot save an empty baseline summary"):
            save_baseline_results(self.results, pd.DataFrame(), self.output_directory, "val")

        self.assertFalse(self.output_directory.exists())

    def test_invalid_split(self):
        """Verify that unsupported dataset splits are rejected."""
        for split in ["validation", "unknown", ""]:
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, "Invalid dataset split"):
                    save_baseline_results(self.results, self.summary, self.output_directory, split)

        self.assertFalse(self.output_directory.exists())

class TestParseArguments(unittest.TestCase):
    """Test command-line argument parsing and validation."""

    def parse_with_arguments(self, arguments: list[str]) -> argparse.Namespace:
        """Parse simulated command-line arguments."""
        with patch("sys.argv", ["evaluate_baselines.py", *arguments]):
            return parse_arguments()

    def assert_parser_error(self, arguments: list[str], expected_message: str):
        """Verify that invalid arguments produce the expected parser error."""
        error_output = StringIO()

        with redirect_stderr(error_output):
            with self.assertRaises(SystemExit) as context:
                self.parse_with_arguments(arguments)

        self.assertEqual(context.exception.code, 2)
        self.assertIn(expected_message, error_output.getvalue())

    def test_default_arguments(self):
        """Verify that all default argument values are correct."""
        arguments = self.parse_with_arguments([])

        self.assertIsInstance(arguments, argparse.Namespace)
        self.assertEqual(arguments.split, "val")
        self.assertIsNone(arguments.configurations)
        self.assertEqual(arguments.output_dir, Path("results/baselines"))
        self.assertIsNone(arguments.limit)
        self.assertEqual(arguments.seed, 42)
        self.assertIsNone(arguments.image_size)

    def test_custom_arguments(self):
        """Verify that multiple custom arguments are parsed correctly."""
        arguments = self.parse_with_arguments([
            "--split", "train",
            "--configurations", "otsu_binary", "kmeans_brighter",
            "--output-dir", "results/custom",
            "--limit", "10",
            "--seed", "123",
        ])

        self.assertEqual(arguments.split, "train")
        self.assertEqual(arguments.configurations, ["otsu_binary", "kmeans_brighter"])
        self.assertEqual(arguments.output_dir, Path("results/custom"))
        self.assertEqual(arguments.limit, 10)
        self.assertEqual(arguments.seed, 123)

    def test_valid_splits(self):
        """Verify that all supported dataset splits are accepted."""
        for split in ["train", "val", "test"]:
            with self.subTest(split=split):
                arguments = self.parse_with_arguments(["--split", split])

                self.assertEqual(arguments.split, split)

    def test_invalid_split(self):
        """Verify that unsupported dataset splits are rejected."""
        self.assert_parser_error(["--split", "validation"], "invalid choice")

    def test_single_configuration(self):
        """Verify that a single configuration is returned as a list."""
        arguments = self.parse_with_arguments(["--configurations", "otsu_binary"])

        self.assertEqual(arguments.configurations, ["otsu_binary"])

    def test_multiple_configurations(self):
        """Verify that multiple configurations preserve their input order."""
        configurations = ["kmeans_brighter", "otsu_binary", "all_background"]

        arguments = self.parse_with_arguments(["--configurations", *configurations])

        self.assertEqual(arguments.configurations, configurations)

    def test_missing_configuration_value(self):
        """Verify that the configurations argument requires at least one value."""
        self.assert_parser_error(["--configurations"], "expected at least one argument")

    def test_output_directory(self):
        """Verify that output directories are converted to Path objects."""
        arguments = self.parse_with_arguments(["--output-dir", "results/custom benchmark"])

        self.assertIsInstance(arguments.output_dir, Path)
        self.assertEqual(arguments.output_dir, Path("results/custom benchmark"))

    def test_positive_limit(self):
        """Verify that strictly positive image limits are accepted."""
        for limit in [1, 5, 150]:
            with self.subTest(limit=limit):
                arguments = self.parse_with_arguments(["--limit", str(limit)])

                self.assertIsInstance(arguments.limit, int)
                self.assertEqual(arguments.limit, limit)

    def test_zero_limit(self):
        """Verify that a zero image limit is rejected."""
        self.assert_parser_error(["--limit", "0"], "--limit must be a strictly positive integer.")

    def test_negative_limit(self):
        """Verify that negative image limits are rejected."""
        self.assert_parser_error(["--limit", "-5"], "--limit must be a strictly positive integer.")

    def test_non_integer_limit(self):
        """Verify that non-integer image limits are rejected."""
        for limit in ["2.5", "invalid"]:
            with self.subTest(limit=limit):
                self.assert_parser_error(["--limit", limit], "invalid int value")

    def test_custom_seed(self):
        """Verify that custom random seeds are converted to integers."""
        arguments = self.parse_with_arguments(["--seed", "123"])

        self.assertIsInstance(arguments.seed, int)
        self.assertEqual(arguments.seed, 123)

    def test_invalid_seed(self):
        """Verify that non-integer random seeds are rejected."""
        self.assert_parser_error(["--seed", "invalid"], "invalid int value")

    def test_unknown_argument(self):
        """Verify that unrecognized command-line arguments are rejected."""
        self.assert_parser_error(["--unknown"], "unrecognized arguments")

    def test_help_argument(self):
        """Verify that the help argument displays usage information."""
        help_output = StringIO()

        with redirect_stdout(help_output):
            with self.assertRaises(SystemExit) as context:
                self.parse_with_arguments(["--help"])

        self.assertEqual(context.exception.code, 0)

        help_text = help_output.getvalue()

        for argument in ["--split", "--configurations", "--output-dir", "--limit", "--seed", "--image-size"]:
            with self.subTest(argument=argument):
                self.assertIn(argument, help_text)

class TestSelectBaselineConfigurations(unittest.TestCase):
    """Test baseline configuration selection and validation."""

    def setUp(self):
        """Create a fresh baseline registry before each test."""
        self.registry = build_baseline_registry()

    def test_default_selection(self):
        """Verify that omitting configuration names selects all configurations."""
        selected = select_baseline_configurations(self.registry)

        self.assertEqual(selected, self.registry)
        self.assertEqual(len(selected), 8)

    def test_explicit_none_selection(self):
        """Verify that explicitly passing None selects all configurations."""
        selected = select_baseline_configurations(self.registry, None)

        self.assertEqual(selected, self.registry)

    def test_independent_dictionary(self):
        """Verify that selection returns an independent dictionary."""
        selected = select_baseline_configurations(self.registry)

        self.assertIsNot(selected, self.registry)

        selected.pop("otsu_binary")

        self.assertIn("otsu_binary", self.registry)
        self.assertEqual(len(self.registry), 8)

    def test_single_configuration(self):
        """Verify that a single requested configuration is selected."""
        selected = select_baseline_configurations(self.registry, ["otsu_binary"])

        self.assertEqual(list(selected), ["otsu_binary"])
        self.assertEqual(len(selected), 1)

    def test_multiple_configurations(self):
        """Verify that only the requested configurations are selected."""
        names = ["all_background", "otsu_binary", "kmeans_brighter"]

        selected = select_baseline_configurations(self.registry, names)

        self.assertEqual(set(selected), set(names))
        self.assertEqual(len(selected), 3)

    def test_explicit_full_selection(self):
        """Verify that all configurations can be selected explicitly."""
        names = list(self.registry)

        selected = select_baseline_configurations(self.registry, names)

        self.assertEqual(selected, self.registry)
        self.assertIsNot(selected, self.registry)

    def test_selection_order(self):
        """Verify that the requested configuration order is preserved."""
        names = ["kmeans_brighter", "otsu_binary", "all_background"]

        selected = select_baseline_configurations(self.registry, names)

        self.assertEqual(list(selected), names)

    def test_predictor_identity(self):
        """Verify that selected predictors are the original callable objects."""
        names = ["otsu_binary", "kmeans_brighter"]

        selected = select_baseline_configurations(self.registry, names)

        for name in names:
            with self.subTest(configuration=name):
                self.assertIs(selected[name], self.registry[name])
                self.assertTrue(callable(selected[name]))

    def test_original_registry_preserved(self):
        """Verify that selection does not modify the original registry."""
        original_registry = self.registry.copy()

        selected = select_baseline_configurations(self.registry, ["otsu_binary"])

        self.assertEqual(self.registry, original_registry)

        selected.clear()

        self.assertEqual(self.registry, original_registry)

    def test_empty_registry(self):
        """Verify that an empty baseline registry is rejected."""
        with self.assertRaisesRegex(ValueError, "The baseline registry is empty"):
            select_baseline_configurations({})

    def test_empty_selection(self):
        """Verify that an explicitly empty selection is rejected."""
        with self.assertRaisesRegex(ValueError, "No baseline configurations were selected"):
            select_baseline_configurations(self.registry, [])

    def test_duplicate_configurations(self):
        """Verify that repeated configuration names are rejected."""
        names = ["otsu_binary", "kmeans_brighter", "otsu_binary"]

        with self.assertRaisesRegex(ValueError, "Duplicate configurations are not allowed"):
            select_baseline_configurations(self.registry, names)

    def test_unknown_configuration(self):
        """Verify that an unknown configuration is rejected."""
        with self.assertRaisesRegex(ValueError, "Unknown baseline configurations"):
            select_baseline_configurations(self.registry, ["unet"])

    def test_multiple_unknown_configurations(self):
        """Verify that all unknown configuration names are reported."""
        names = ["unet", "otsu_binary", "segformer"]

        with self.assertRaises(ValueError) as context:
            select_baseline_configurations(self.registry, names)

        message = str(context.exception)

        self.assertEqual(message, "Unknown baseline configurations: ['segformer', 'unet']")

class TestMain(unittest.TestCase):
    """Test the orchestration of the baseline segmentation benchmark."""

    def setUp(self):
        """Prepare simulated arguments, dataset metadata and benchmark results."""
        self.arguments = argparse.Namespace(
            split="val",
            configurations=None,
            output_dir=Path("results/baselines"),
            limit=None,
            seed=42,
            image_size=None,
        )

        self.registry = {
            "otsu_binary": Mock(),
            "kmeans_brighter": Mock(),
        }

        self.selected_registry = self.registry.copy()

        self.split_dataframe = pd.DataFrame({
            "image_id": ["image_1", "image_2", "image_3"],
        })

        self.results = pd.DataFrame({
            "configuration": ["otsu_binary"],
            "image_id": ["image_1"],
            "dice": [0.8],
        })

        self.summary = pd.DataFrame({
            "configuration": ["otsu_binary"],
            "num_images": [1],
            "macro_accuracy": [0.9],
            "macro_dice": [0.8],
            "std_dice": [0.0],
            "micro_dice": [0.8],
            "macro_iou": [2 / 3],
            "micro_iou": [2 / 3],
            "mean_inference_time_ms": [1.5],
        })

        self.results_path = Path("results/baselines/val_per_image.csv")
        self.summary_path = Path("results/baselines/val_summary.csv")

        self.output = StringIO()

        self.mock_parse = self.start_mock("parse_arguments", self.arguments)
        self.mock_build = self.start_mock("build_baseline_registry", self.registry)
        self.mock_select = self.start_mock("select_baseline_configurations", self.selected_registry)
        self.mock_load = self.start_mock("load_split_dataframe", self.split_dataframe)
        self.mock_evaluate = self.start_mock("evaluate_baseline_configurations", self.results)
        self.mock_summarize = self.start_mock("summarize_baseline_results", self.summary)
        self.mock_save = self.start_mock("save_baseline_results", (self.results_path, self.summary_path))

    def start_mock(self, function_name: str, return_value) -> Mock:
        """Replace a benchmark function and register automatic cleanup."""
        patcher = patch(f"scripts.evaluate_baselines.{function_name}", return_value=return_value)

        mocked_function = patcher.start()
        self.addCleanup(patcher.stop)

        return mocked_function

    def run_main(self):
        """Execute the benchmark entry point while capturing its output."""
        with redirect_stdout(self.output):
            main()

    def test_default_execution(self):
        """Verify that the default benchmark executes every pipeline stage."""
        self.run_main()

        self.mock_parse.assert_called_once_with()
        self.mock_build.assert_called_once_with(seed=42)
        self.mock_select.assert_called_once_with(self.registry, None)
        self.mock_load.assert_called_once_with("val")
        self.mock_evaluate.assert_called_once()
        self.mock_summarize.assert_called_once()
        self.mock_save.assert_called_once()

    def test_custom_seed(self):
        """Verify that the requested random seed is transmitted."""
        self.arguments.seed = 123

        self.run_main()

        self.mock_build.assert_called_once_with(seed=123)

    def test_custom_split(self):
        """Verify that the requested dataset split is loaded."""
        self.arguments.split = "train"

        self.run_main()

        self.mock_load.assert_called_once_with("train")

    def test_selected_configurations(self):
        """Verify that requested configuration names are transmitted."""
        self.arguments.configurations = ["otsu_binary"]
        self.selected_registry = {"otsu_binary": self.registry["otsu_binary"]}
        self.mock_select.return_value = self.selected_registry

        self.run_main()

        self.mock_select.assert_called_once_with(self.registry, ["otsu_binary"])

        registry, dataframe = self.mock_evaluate.call_args.args

        self.assertIs(registry, self.selected_registry)
        self.assertIs(dataframe, self.split_dataframe)

    def test_image_limit(self):
        """Verify that evaluation uses only the requested number of images."""
        self.arguments.limit = 2

        self.run_main()

        registry, dataframe = self.mock_evaluate.call_args.args

        self.assertEqual(len(dataframe), 2)
        self.assertEqual(dataframe["image_id"].tolist(), ["image_1", "image_2"])

    def test_original_dataframe_preserved(self):
        """Verify that limiting images does not modify the original DataFrame."""
        original_dataframe = self.split_dataframe.copy(deep=True)
        self.arguments.limit = 2

        self.run_main()

        registry, dataframe = self.mock_evaluate.call_args.args

        self.assertIsNot(dataframe, self.split_dataframe)
        pd.testing.assert_frame_equal(self.split_dataframe, original_dataframe)

    def test_custom_output_directory(self):
        """Verify that a custom output directory is respected."""
        self.arguments.output_dir = Path("results/custom")

        self.run_main()

        self.assertEqual(self.mock_save.call_args.kwargs["output_directory"], Path("results/custom"))

    def test_smoke_test_directory(self):
        """Verify that limited evaluations use the smoke test directory."""
        self.arguments.limit = 2

        self.run_main()

        expected_directory = self.arguments.output_dir / "smoke_tests"

        self.assertEqual(self.mock_save.call_args.kwargs["output_directory"], expected_directory)

    def test_selected_configurations_directory(self):
        """Verify that selected validation configurations use a separate directory."""
        self.arguments.configurations = ["otsu_binary"]

        self.run_main()

        expected_directory = self.arguments.output_dir / "selected_configurations"

        self.assertEqual(self.mock_save.call_args.kwargs["output_directory"], expected_directory)

    def test_smoke_test_directory_priority(self):
        """Verify that smoke test isolation takes priority over configuration selection."""
        self.arguments.configurations = ["otsu_binary"]
        self.arguments.limit = 2

        self.run_main()

        expected_directory = self.arguments.output_dir / "smoke_tests"

        self.assertEqual(self.mock_save.call_args.kwargs["output_directory"], expected_directory)

    def test_test_split_without_configurations(self):
        """Verify that test evaluation requires explicit configuration selection."""
        self.arguments.split = "test"

        with self.assertRaisesRegex(ValueError, "Test evaluation requires explicitly selected baseline configurations"):
            self.run_main()

        self.mock_build.assert_not_called()
        self.mock_select.assert_not_called()
        self.mock_load.assert_not_called()
        self.mock_evaluate.assert_not_called()
        self.mock_summarize.assert_not_called()
        self.mock_save.assert_not_called()

    def test_test_split_with_configurations(self):
        """Verify that explicitly selected configurations can be evaluated on the test split."""
        self.arguments.split = "test"
        self.arguments.configurations = ["otsu_binary"]

        self.run_main()

        self.mock_load.assert_called_once_with("test")
        self.mock_evaluate.assert_called_once()

        self.assertEqual(self.mock_save.call_args.kwargs["output_directory"], self.arguments.output_dir)
        self.assertEqual(self.mock_save.call_args.kwargs["split"], "test")

    def test_summary_receives_evaluation_results(self):
        """Verify that aggregation receives the original evaluation results."""
        self.run_main()

        self.mock_summarize.assert_called_once()

        received_results = self.mock_summarize.call_args.args[0]

        self.assertIs(received_results, self.results)

    def test_save_receives_benchmark_results(self):
        """Verify that saving receives the correct results and metadata."""
        self.run_main()

        self.mock_save.assert_called_once()

        arguments = self.mock_save.call_args.kwargs

        self.assertIs(arguments["results"], self.results)
        self.assertIs(arguments["summary"], self.summary)
        self.assertEqual(arguments["output_directory"], self.arguments.output_dir)
        self.assertEqual(arguments["split"], "val")

    def test_pipeline_execution_order(self):
        """Verify that benchmark stages execute in the expected order."""
        pipeline = Mock()

        pipeline.attach_mock(self.mock_parse, "parse")
        pipeline.attach_mock(self.mock_build, "build")
        pipeline.attach_mock(self.mock_select, "select")
        pipeline.attach_mock(self.mock_load, "load")
        pipeline.attach_mock(self.mock_evaluate, "evaluate")
        pipeline.attach_mock(self.mock_summarize, "summarize")
        pipeline.attach_mock(self.mock_save, "save")

        self.run_main()

        actual_order = [call[0] for call in pipeline.mock_calls]
        expected_order = ["parse", "build", "select", "load", "evaluate", "summarize", "save"]

        self.assertEqual(actual_order, expected_order)

    def test_console_output(self):
        """Verify that benchmark information and output paths are displayed."""
        self.run_main()

        output = self.output.getvalue()

        expected_messages = [
            "Baseline segmentation benchmark",
            "Split: val",
            "Number of images: 3",
            "Number of configurations: 2",
            "Total predictions: 6",
            "Random seed: 42",
            "Image resolution: original",
            "Benchmark summary:",
            "Results successfully saved:",
            str(self.results_path),
            str(self.summary_path),
        ]

        for message in expected_messages:
            with self.subTest(message=message):
                self.assertIn(message, output)

if __name__ == "__main__":
    unittest.main()