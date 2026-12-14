import io
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image

from scripts.plot_training_history import (
    REQUIRED_COLUMNS,
    generate_training_figures, load_training_history,
    main, parse_args,
    plot_epoch_duration, plot_generalization_gap, plot_loss_curves, plot_metric_curves, print_training_summary,
)


def create_sample_history() -> pd.DataFrame:
    """Create a deterministic synthetic training history."""
    return pd.DataFrame({
        "epoch": [1, 2, 3],
        "train_loss": [0.8, 0.6, 0.4],
        "val_loss": [0.9, 0.5, 0.6],
        "train_macro_dice": [0.3, 0.5, 0.7],
        "val_macro_dice": [0.2, 0.6, 0.5],
        "train_micro_dice": [0.35, 0.55, 0.75],
        "val_micro_dice": [0.25, 0.65, 0.55],
        "train_macro_iou": [0.2, 0.4, 0.6],
        "val_macro_iou": [0.15, 0.5, 0.4],
        "train_micro_iou": [0.212121, 0.379310, 0.6],
        "val_micro_iou": [0.142857, 0.481481, 0.379310],
        "train_duration_seconds": [10.0, 11.0, 12.0],
        "val_duration_seconds": [2.0, 2.0, 3.0],
    })


class TestLoadTrainingHistory(unittest.TestCase):
    """Test training history loading and validation."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.history_path = Path(self.temp_dir.name) / "history.csv"
        self.history = create_sample_history()

    def save_history(self, history):
        """Save a synthetic history to the temporary CSV file."""
        history.to_csv(self.history_path, index=False)

    def test_valid_history(self):
        self.save_history(self.history)

        result = load_training_history(self.history_path)

        pd.testing.assert_frame_equal(result, self.history)

    def test_string_path(self):
        self.save_history(self.history)

        result = load_training_history(str(self.history_path))

        self.assertEqual(len(result), 3)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_training_history(self.history_path)

    def test_empty_history(self):
        self.save_history(self.history.iloc[:0])

        with self.assertRaises(ValueError):
            load_training_history(self.history_path)

    def test_missing_required_columns(self):
        for column in REQUIRED_COLUMNS:
            with self.subTest(column=column):
                history = self.history.drop(columns=[column])
                self.save_history(history)

                with self.assertRaises(ValueError):
                    load_training_history(self.history_path)

    def test_extra_columns_preserved(self):
        self.history["learning_rate"] = 0.001
        self.save_history(self.history)

        result = load_training_history(self.history_path)

        self.assertIn("learning_rate", result.columns)

    def test_unsorted_epochs(self):
        self.save_history(self.history.iloc[::-1])

        result = load_training_history(self.history_path)

        self.assertEqual(result["epoch"].tolist(), [1, 2, 3])

    def test_duplicate_epochs(self):
        self.history["epoch"] = [1, 2, 2]
        self.save_history(self.history)

        with self.assertRaises(ValueError):
            load_training_history(self.history_path)

    def test_missing_epoch(self):
        self.history["epoch"] = [1, 2, 4]
        self.save_history(self.history)

        with self.assertRaises(ValueError):
            load_training_history(self.history_path)

    def test_invalid_starting_epoch(self):
        self.history["epoch"] = [2, 3, 4]
        self.save_history(self.history)

        with self.assertRaises(ValueError):
            load_training_history(self.history_path)

    def test_fractional_epoch(self):
        self.history["epoch"] = [1.0, 2.5, 3.0]
        self.save_history(self.history)

        with self.assertRaises(ValueError):
            load_training_history(self.history_path)

    def test_non_finite_values(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                history = self.history.copy()
                history.loc[0, "train_loss"] = value
                self.save_history(history)

                with self.assertRaises(ValueError):
                    load_training_history(self.history_path)

    def test_invalid_metric_ranges(self):
        metric_columns = [column for column in REQUIRED_COLUMNS if "dice" in column or "iou" in column]

        for column in metric_columns:
            for value in [-0.1, 1.1]:
                with self.subTest(column=column, value=value):
                    history = self.history.copy()
                    history.loc[0, column] = value
                    self.save_history(history)

                    with self.assertRaises(ValueError):
                        load_training_history(self.history_path)

    def test_metric_boundary_values(self):
        self.history.loc[0, "val_macro_dice"] = 0.0
        self.history.loc[1, "val_macro_dice"] = 1.0
        self.save_history(self.history)

        result = load_training_history(self.history_path)

        self.assertEqual(result.loc[0, "val_macro_dice"], 0.0)
        self.assertEqual(result.loc[1, "val_macro_dice"], 1.0)

    def test_negative_losses_and_durations(self):
        columns = [
            "train_loss",
            "val_loss",
            "train_duration_seconds",
            "val_duration_seconds",
        ]

        for column in columns:
            with self.subTest(column=column):
                history = self.history.copy()
                history.loc[0, column] = -1.0
                self.save_history(history)

                with self.assertRaises(ValueError):
                    load_training_history(self.history_path)

    def test_non_numeric_values(self):
        self.history["train_loss"] = ["invalid", "0.6", "0.4"]
        self.save_history(self.history)

        with self.assertRaises(ValueError):
            load_training_history(self.history_path)


class TestTrainingPlots(unittest.TestCase):
    """Test training history figure construction."""

    def setUp(self):
        self.history = create_sample_history()
        self.best_epoch = 2
        self.addCleanup(plt.close, "all")

    def test_loss_figure(self):
        figure = plot_loss_curves(self.history, self.best_epoch)

        self.assertIsInstance(figure, plt.Figure)
        self.assertEqual(len(figure.axes), 1)

    def test_loss_curve_values(self):
        figure = plot_loss_curves(self.history, self.best_epoch)
        ax = figure.axes[0]

        np.testing.assert_allclose(ax.lines[0].get_ydata(), self.history["train_loss"])
        np.testing.assert_allclose(ax.lines[1].get_ydata(), self.history["val_loss"])

    def test_best_epoch_marker(self):
        figure = plot_loss_curves(self.history, self.best_epoch)
        marker = figure.axes[0].lines[2]

        np.testing.assert_allclose(marker.get_xdata(), [2, 2])

    def test_dice_figure(self):
        figure = plot_metric_curves(self.history, "dice", self.best_epoch)

        self.assertEqual(len(figure.axes), 2)

    def test_iou_figure(self):
        figure = plot_metric_curves(self.history, "iou", self.best_epoch)

        self.assertEqual(len(figure.axes), 2)

    def test_metric_curve_values(self):
        for metric in ["dice", "iou"]:
            with self.subTest(metric=metric):
                figure = plot_metric_curves(self.history, metric, self.best_epoch)

                for ax, aggregation in zip(figure.axes, ["macro", "micro"]):
                    train_column = f"train_{aggregation}_{metric}"
                    val_column = f"val_{aggregation}_{metric}"

                    np.testing.assert_allclose(ax.lines[0].get_ydata(), self.history[train_column])
                    np.testing.assert_allclose(ax.lines[1].get_ydata(), self.history[val_column])

    def test_metric_axis_limits(self):
        figure = plot_metric_curves(self.history, "dice", self.best_epoch)

        for ax in figure.axes:
            self.assertEqual(ax.get_ylim(), (0.0, 1.0))

    def test_unsupported_metric(self):
        with self.assertRaises(ValueError):
            plot_metric_curves(self.history, "accuracy", self.best_epoch)

    def test_generalization_gap_figure(self):
        figure = plot_generalization_gap(self.history, self.best_epoch)

        self.assertEqual(len(figure.axes), 2)

    def test_loss_gap_values(self):
        figure = plot_generalization_gap(self.history, self.best_epoch)

        expected = self.history["val_loss"] - self.history["train_loss"]
        actual = figure.axes[0].lines[0].get_ydata()

        np.testing.assert_allclose(actual, expected)

    def test_dice_gap_values(self):
        figure = plot_generalization_gap(self.history, self.best_epoch)

        expected = self.history["train_macro_dice"] - self.history["val_macro_dice"]
        actual = figure.axes[1].lines[0].get_ydata()

        np.testing.assert_allclose(actual, expected)

    def test_epoch_duration_figure(self):
        figure = plot_epoch_duration(self.history)

        self.assertEqual(len(figure.axes), 1)

    def test_stacked_duration_bars(self):
        figure = plot_epoch_duration(self.history)
        ax = figure.axes[0]

        train_bars = ax.containers[0]
        val_bars = ax.containers[1]

        for index, (train_bar, val_bar) in enumerate(zip(train_bars, val_bars)):
            train_duration = self.history.loc[index, "train_duration_seconds"]
            val_duration = self.history.loc[index, "val_duration_seconds"]

            self.assertAlmostEqual(train_bar.get_height(), train_duration)
            self.assertAlmostEqual(val_bar.get_height(), val_duration)
            self.assertAlmostEqual(val_bar.get_y(), train_duration)

    def test_mean_duration_marker(self):
        figure = plot_epoch_duration(self.history)

        expected = (self.history["train_duration_seconds"] + self.history["val_duration_seconds"]).mean()
        actual = figure.axes[0].lines[0].get_ydata()

        np.testing.assert_allclose(actual, [expected, expected])

    def test_all_figures_render(self):
        figures = [
            plot_loss_curves(self.history, self.best_epoch),
            plot_metric_curves(self.history, "dice", self.best_epoch),
            plot_metric_curves(self.history, "iou", self.best_epoch),
            plot_generalization_gap(self.history, self.best_epoch),
            plot_epoch_duration(self.history),
        ]

        for figure in figures:
            figure.canvas.draw()

            self.assertGreater(len(figure.axes), 0)

    def test_history_not_modified(self):
        original = self.history.copy(deep=True)

        plot_loss_curves(self.history, self.best_epoch)
        plot_metric_curves(self.history, "dice", self.best_epoch)
        plot_metric_curves(self.history, "iou", self.best_epoch)
        plot_generalization_gap(self.history, self.best_epoch)
        plot_epoch_duration(self.history)

        pd.testing.assert_frame_equal(self.history, original)


class TestGenerateTrainingFigures(unittest.TestCase):
    """Test figure generation and persistence."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.addCleanup(plt.close, "all")

        self.output_dir = Path(self.temp_dir.name) / "figures"
        self.history = create_sample_history()

    def test_generate_all_figures(self):
        paths = generate_training_figures(self.history, self.output_dir, dpi=50)

        expected_names = {
            "loss_curves",
            "dice_curves",
            "iou_curves",
            "generalization_gap",
            "epoch_duration",
        }

        self.assertEqual(set(paths), expected_names)

        for name, path in paths.items():
            self.assertEqual(path, self.output_dir / f"{name}.png")
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

    def test_saved_files_are_valid_png(self):
        paths = generate_training_figures(self.history, self.output_dir, dpi=50)

        for path in paths.values():
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()

    def test_saved_dpi(self):
        paths = generate_training_figures(self.history, self.output_dir, dpi=100)

        with Image.open(paths["loss_curves"]) as image:
            horizontal_dpi, vertical_dpi = image.info["dpi"]

            self.assertAlmostEqual(horizontal_dpi, 100, delta=0.1)
            self.assertAlmostEqual(vertical_dpi, 100, delta=0.1)

    def test_figures_closed_after_generation(self):
        initial_figures = set(plt.get_fignums())

        generate_training_figures(self.history, self.output_dir, dpi=50)

        self.assertEqual(set(plt.get_fignums()), initial_figures)

    def test_invalid_dpi(self):
        for dpi in [0, -1, 1.5, True, "150"]:
            with self.subTest(dpi=dpi):
                with self.assertRaises(ValueError):
                    generate_training_figures(self.history, self.output_dir, dpi=dpi)

    def test_figure_closed_after_save_failure(self):
        initial_figures = set(plt.get_fignums())

        with patch("scripts.plot_training_history.save_figure", side_effect=OSError("Save failed")):
            with self.assertRaises(OSError):
                generate_training_figures(self.history, self.output_dir)

        self.assertEqual(set(plt.get_fignums()), initial_figures)

    def test_best_epoch_selection(self):
        with patch("scripts.plot_training_history.plot_loss_curves", wraps=plot_loss_curves) as mocked_plot:
            generate_training_figures(self.history, self.output_dir, dpi=50)

        self.assertEqual(mocked_plot.call_args.args[1], 2)


class TestTrainingSummary(unittest.TestCase):
    """Test experimental summary reporting."""

    def test_summary_values(self):
        history = create_sample_history()
        output = io.StringIO()

        with redirect_stdout(output):
            print_training_summary(history)

        text = output.getvalue()

        self.assertIn("Completed epochs: 3", text)
        self.assertIn("Best epoch: 2", text)
        self.assertIn("Best validation Macro Dice: 0.600000", text)
        self.assertIn("Validation loss at best epoch: 0.500000", text)
        self.assertIn("Validation Macro Dice gain: 30.00 percentage points", text)
        self.assertIn("Total training time: 33.00 seconds", text)
        self.assertIn("Total validation time: 7.00 seconds", text)
        self.assertIn("Total computation time: 40.00 seconds", text)
        self.assertIn("Mean epoch duration: 13.33 seconds", text)


class TestVisualizationCLI(unittest.TestCase):
    """Test command-line arguments and end-to-end execution."""

    def test_default_dpi(self):
        arguments = [
            "plot_training_history",
            "--history", "history.csv",
            "--output-dir", "figures",
        ]

        with patch("sys.argv", arguments):
            args = parse_args()

        self.assertEqual(args.dpi, 150)
        self.assertEqual(args.history, Path("history.csv"))
        self.assertEqual(args.output_dir, Path("figures"))

    def test_custom_dpi(self):
        arguments = [
            "plot_training_history",
            "--history", "history.csv",
            "--output-dir", "figures",
            "--dpi", "100",
        ]

        with patch("sys.argv", arguments):
            args = parse_args()

        self.assertEqual(args.dpi, 100)

    def test_missing_required_arguments(self):
        with patch("sys.argv", ["plot_training_history"]):
            with patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as context:
                    parse_args()

        self.assertEqual(context.exception.code, 2)

    def test_end_to_end_execution(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = Path(temp_dir) / "history.csv"
            output_dir = Path(temp_dir) / "figures"

            create_sample_history().to_csv(history_path, index=False)

            arguments = [
                "plot_training_history",
                "--history", str(history_path),
                "--output-dir", str(output_dir),
                "--dpi", "50",
            ]

            output = io.StringIO()

            with patch("sys.argv", arguments):
                with redirect_stdout(output):
                    main()

            self.assertEqual(len(list(output_dir.glob("*.png"))), 5)
            self.assertIn("Generated figures: 5", output.getvalue())
            self.assertIn("Training history visualization completed successfully.", output.getvalue())


if __name__ == "__main__":
    unittest.main()