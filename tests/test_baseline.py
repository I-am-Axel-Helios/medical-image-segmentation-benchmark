import unittest
import numpy as np

from src.models.baseline import predict_all_background, predict_all_foreground, predict_otsu
from src.models.baseline import prepare_kmeans_features, cluster_kmeans_features, select_foreground_cluster, predict_kmeans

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


class TestOtsuBaseline(unittest.TestCase):

    def setUp(self):
        self.grayscale = np.array([[10, 20, 20, 30], [180, 190, 200, 210]], dtype=np.uint8)
        self.rgb = np.repeat(self.grayscale[:, :, np.newaxis], 3, axis=2)
        self.expected_binary = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.uint8)
        self.expected_inverse = 1 - self.expected_binary

    def test_output_shape(self):
        self.assertEqual(predict_otsu(self.grayscale).shape, self.grayscale.shape)
        self.assertEqual(predict_otsu(self.rgb).shape, self.rgb.shape[:2])

    def test_output_dtype(self):
        self.assertEqual(predict_otsu(self.grayscale).dtype, np.uint8)

    def test_binary_values(self):
        for inverse in (False, True):
            with self.subTest(inverse=inverse):
                prediction = predict_otsu(self.grayscale, inverse=inverse)
                self.assertTrue(np.all(np.isin(prediction, [0, 1])))

    def test_binary_segmentation(self):
        prediction = predict_otsu(self.grayscale)
        np.testing.assert_array_equal(prediction, self.expected_binary)

    def test_inverse_segmentation(self):
        prediction = predict_otsu(self.grayscale, inverse=True)
        np.testing.assert_array_equal(prediction, self.expected_inverse)

    def test_complementarity(self):
        binary = predict_otsu(self.grayscale)
        inverse = predict_otsu(self.grayscale, inverse=True)
        np.testing.assert_array_equal(binary + inverse, np.ones_like(binary))

    def test_rgb_grayscale_consistency(self):
        grayscale_prediction = predict_otsu(self.grayscale)
        rgb_prediction = predict_otsu(self.rgb)
        np.testing.assert_array_equal(grayscale_prediction, rgb_prediction)

    def test_constant_image(self):
        for intensity in (0, 128, 255):
            with self.subTest(intensity=intensity):
                image = np.full((8, 8), intensity, dtype=np.uint8)
                binary = predict_otsu(image)
                inverse = predict_otsu(image, inverse=True)
                self.assertEqual(np.unique(binary).size, 1)
                np.testing.assert_array_equal(binary + inverse, np.ones_like(binary))

    def test_input_not_modified(self):
        for image in (self.grayscale, self.rgb):
            original = image.copy()
            predict_otsu(image)
            np.testing.assert_array_equal(image, original)

    def test_deterministic_prediction(self):
        first_prediction = predict_otsu(self.grayscale)
        second_prediction = predict_otsu(self.grayscale)
        np.testing.assert_array_equal(first_prediction, second_prediction)

    def test_perfect_segmentation_metrics(self):
        """Verify perfect metrics when Otsu correctly segments the target."""
        prediction = predict_otsu(self.grayscale)
        metrics = compute_segmentation_metrics(prediction, self.expected_binary)

        for metric_name, value in metrics.items():
            with self.subTest(metric=metric_name):
                self.assertAlmostEqual(value, 1.0)

    def test_inverse_segmentation_metrics(self):
        """Verify zero metrics when the prediction is the target complement."""
        prediction = predict_otsu(self.grayscale, inverse=True)
        metrics = compute_segmentation_metrics(prediction, self.expected_binary)

        for metric_name, value in metrics.items():
            with self.subTest(metric=metric_name):
                self.assertAlmostEqual(value, 0.0)


class TestKMeansFeatures(unittest.TestCase):
    """Test CIELAB feature extraction for K-means segmentation."""

    def setUp(self):
        """Create a synthetic RGB image with known colors."""
        self.image = np.array([[[0, 0, 0], [255, 255, 255]], [[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)

    def test_feature_shape(self):
        """Verify that each pixel produces three CIELAB features."""
        features = prepare_kmeans_features(self.image)
        self.assertEqual(features.shape, (4, 3))

    def test_feature_dtype(self):
        """Verify compatibility with OpenCV K-means."""
        features = prepare_kmeans_features(self.image)
        self.assertEqual(features.dtype, np.float32)

    def test_finite_features(self):
        """Verify that all extracted features are finite."""
        features = prepare_kmeans_features(self.image)
        self.assertTrue(np.isfinite(features).all())

    def test_black_and_white_conversion(self):
        """Verify the CIELAB coordinates of black and white pixels."""
        features = prepare_kmeans_features(self.image)
        np.testing.assert_allclose(features[0], [0, 0, 0], atol=0.1)
        np.testing.assert_allclose(features[1], [100, 0, 0], atol=0.1)

    def test_color_conversion(self):
        """Verify the chromatic properties of red and green pixels."""
        features = prepare_kmeans_features(self.image)
        self.assertGreater(features[2, 1], 0)
        self.assertLess(features[3, 1], 0)

    def test_input_not_modified(self):
        """Verify that feature extraction preserves the input image."""
        original = self.image.copy()
        prepare_kmeans_features(self.image)
        np.testing.assert_array_equal(self.image, original)

    def test_invalid_image_shape(self):
        """Verify that non-RGB images are rejected."""
        image = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            prepare_kmeans_features(image)


class TestKMeansClustering(unittest.TestCase):
    """Test K-means clustering on synthetic CIELAB features."""

    def setUp(self):
        """Create two well-separated groups of observations."""
        self.features = np.array([[10, 0, 0], [20, 0, 0], [80, 0, 0], [90, 0, 0]], dtype=np.float32)

    def test_label_shape(self):
        """Verify that each observation receives one cluster label."""
        _, labels, _ = cluster_kmeans_features(self.features)
        self.assertEqual(labels.shape, (4,))

    def test_center_shape(self):
        """Verify that two three-dimensional centers are returned."""
        _, _, centers = cluster_kmeans_features(self.features)
        self.assertEqual(centers.shape, (2, 3))

    def test_label_values(self):
        """Verify that both expected cluster labels are present."""
        _, labels, _ = cluster_kmeans_features(self.features)
        np.testing.assert_array_equal(np.unique(labels), [0, 1])

    def test_cluster_membership(self):
        """Verify that nearby observations belong to the same cluster."""
        _, labels, _ = cluster_kmeans_features(self.features)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])

    def test_cluster_centers(self):
        """Verify the numerical values of the computed centers."""
        _, _, centers = cluster_kmeans_features(self.features)
        sorted_centers = centers[np.argsort(centers[:, 0])]
        expected = np.array([[15, 0, 0], [85, 0, 0]], dtype=np.float32)
        np.testing.assert_allclose(sorted_centers, expected, atol=1e-5)

    def test_compactness(self):
        """Verify the within-cluster sum of squared distances."""
        compactness, _, _ = cluster_kmeans_features(self.features)
        self.assertAlmostEqual(compactness, 100.0, places=5)

    def test_reproducibility(self):
        """Verify reproducibility with the same random seed."""
        compactness1, labels1, centers1 = cluster_kmeans_features(self.features, seed=42)
        compactness2, labels2, centers2 = cluster_kmeans_features(self.features, seed=42)
        self.assertAlmostEqual(compactness1, compactness2, places=5)
        np.testing.assert_array_equal(labels1, labels2)
        np.testing.assert_allclose(centers1, centers2, atol=1e-5)

    def test_input_not_modified(self):
        """Verify that clustering preserves the input features."""
        original = self.features.copy()
        cluster_kmeans_features(self.features)
        np.testing.assert_array_equal(self.features, original)


class TestKMeansForegroundSelection(unittest.TestCase):
    """Test foreground cluster selection strategies."""

    def setUp(self):
        """Create clusters with different sizes and lightness values."""
        self.labels = np.array([0, 0, 0, 0, 1, 1], dtype=np.int32)
        self.centers = np.array([[80, 12, 25], [30, 35, 18]], dtype=np.float32)

    def test_brighter_strategy(self):
        """Verify selection of the brightest cluster."""
        self.assertEqual(select_foreground_cluster(self.labels, self.centers, "brighter"), 0)

    def test_darker_strategy(self):
        """Verify selection of the darkest cluster."""
        self.assertEqual(select_foreground_cluster(self.labels, self.centers, "darker"), 1)

    def test_smaller_strategy(self):
        """Verify selection of the smallest cluster."""
        self.assertEqual(select_foreground_cluster(self.labels, self.centers, "smaller"), 1)

    def test_larger_strategy(self):
        """Verify selection of the largest cluster."""
        self.assertEqual(select_foreground_cluster(self.labels, self.centers, "larger"), 0)

    def test_lightness_tie(self):
        """Verify deterministic selection when lightness values are equal."""
        centers = self.centers.copy()
        centers[:, 0] = 50

        for strategy in ["brighter", "darker"]:
            with self.subTest(strategy=strategy):
                self.assertEqual(select_foreground_cluster(self.labels, centers, strategy), 0)

    def test_size_tie(self):
        """Verify deterministic selection when cluster sizes are equal."""
        labels = np.array([0, 0, 1, 1], dtype=np.int32)

        for strategy in ["smaller", "larger"]:
            with self.subTest(strategy=strategy):
                self.assertEqual(select_foreground_cluster(labels, self.centers, strategy), 0)

    def test_invalid_strategy(self):
        """Verify rejection of an unknown selection strategy."""
        with self.assertRaises(ValueError):
            select_foreground_cluster(self.labels, self.centers, "unknown")

    def test_invalid_labels(self):
        """Verify rejection of unexpected cluster identifiers."""
        labels = np.array([0, 1, 2], dtype=np.int32)

        with self.assertRaises(ValueError):
            select_foreground_cluster(labels, self.centers, "smaller")

    def test_empty_labels(self):
        """Verify rejection of an empty label array."""
        labels = np.array([], dtype=np.int32)

        with self.assertRaises(ValueError):
            select_foreground_cluster(labels, self.centers, "smaller")

    def test_missing_cluster(self):
        """Verify rejection when one cluster has no observations."""
        labels = np.array([0, 0, 0], dtype=np.int32)

        with self.assertRaises(ValueError):
            select_foreground_cluster(labels, self.centers, "smaller")

    def test_invalid_center_shape(self):
        """Verify rejection of incorrectly shaped cluster centers."""
        centers = np.zeros((3, 3), dtype=np.float32)

        with self.assertRaises(ValueError):
            select_foreground_cluster(self.labels, centers, "brighter")

    def test_non_finite_centers(self):
        """Verify rejection of non-finite center values."""
        centers = self.centers.copy()
        centers[0, 0] = np.nan

        with self.assertRaises(ValueError):
            select_foreground_cluster(self.labels, centers, "brighter")


class TestKMeansPrediction(unittest.TestCase):
    """Test end-to-end K-means segmentation and metric integration."""

    def setUp(self):
        """Create a synthetic RGB image and its reference mask."""
        self.image = np.full((2, 4, 3), 255, dtype=np.uint8)
        self.image[0, 2] = 0
        self.image[1, 1] = 0
        self.target = np.array([[0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.uint8)
        self.strategies = ["brighter", "darker", "smaller", "larger"]

    def test_output_shape(self):
        """Verify that predictions preserve the spatial image dimensions."""
        for strategy in self.strategies:
            with self.subTest(strategy=strategy):
                self.assertEqual(predict_kmeans(self.image, strategy=strategy).shape, (2, 4))

    def test_output_dtype(self):
        """Verify that predictions use unsigned 8-bit integers."""
        for strategy in self.strategies:
            with self.subTest(strategy=strategy):
                self.assertEqual(predict_kmeans(self.image, strategy=strategy).dtype, np.uint8)

    def test_binary_output(self):
        """Verify that predictions contain only binary values."""
        for strategy in self.strategies:
            with self.subTest(strategy=strategy):
                mask = predict_kmeans(self.image, strategy=strategy)
                self.assertTrue(np.isin(mask, [0, 1]).all())

    def test_darker_prediction(self):
        """Verify segmentation of the darker region."""
        np.testing.assert_array_equal(predict_kmeans(self.image, strategy="darker"), self.target)

    def test_brighter_prediction(self):
        """Verify segmentation of the brighter region."""
        np.testing.assert_array_equal(predict_kmeans(self.image, strategy="brighter"), 1 - self.target)

    def test_smaller_prediction(self):
        """Verify segmentation of the smallest region."""
        np.testing.assert_array_equal(predict_kmeans(self.image, strategy="smaller"), self.target)

    def test_larger_prediction(self):
        """Verify segmentation of the largest region."""
        np.testing.assert_array_equal(predict_kmeans(self.image, strategy="larger"), 1 - self.target)

    def test_reproducibility(self):
        """Verify identical predictions with the same random seed."""
        prediction1 = predict_kmeans(self.image, seed=42)
        prediction2 = predict_kmeans(self.image, seed=42)
        np.testing.assert_array_equal(prediction1, prediction2)

    def test_input_not_modified(self):
        """Verify that segmentation preserves the input image."""
        original = self.image.copy()
        predict_kmeans(self.image)
        np.testing.assert_array_equal(self.image, original)

    def test_invalid_strategy(self):
        """Verify rejection of an unknown prediction strategy."""
        with self.assertRaises(ValueError):
            predict_kmeans(self.image, strategy="unknown")

    def test_perfect_segmentation_metrics(self):
        """Verify metric values for a perfect K-means prediction."""
        prediction = predict_kmeans(self.image, strategy="smaller")
        metrics = compute_segmentation_metrics(prediction, self.target)

        for metric in ["accuracy", "precision", "recall", "specificity", "balanced_accuracy", "dice", "iou", "f1_score"]:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(metrics[metric], 1.0)

    def test_inverse_segmentation_metrics(self):
        """Verify metric values for a completely inverted prediction."""
        prediction = predict_kmeans(self.image, strategy="larger")
        metrics = compute_segmentation_metrics(prediction, self.target)

        for metric in ["accuracy", "precision", "recall", "specificity", "balanced_accuracy", "dice", "iou", "f1_score"]:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(metrics[metric], 0.0)

    def test_uniform_image(self):
        """Verify valid binary output for a uniform RGB image."""
        image = np.full((4, 4, 3), 128, dtype=np.uint8)

        for strategy in self.strategies:
            with self.subTest(strategy=strategy):
                mask = predict_kmeans(image, strategy=strategy)
                self.assertEqual(mask.shape, (4, 4))
                self.assertEqual(mask.dtype, np.uint8)
                self.assertTrue(np.isin(mask, [0, 1]).all())

if __name__ == "__main__":
    unittest.main()