import numpy as np
import cv2

def predict_all_background(image: np.ndarray) -> np.ndarray:
    """Predict every pixel as background."""
    height, width = image.shape[:2]
    return np.zeros((height, width), dtype=np.uint8)

def predict_all_foreground(image: np.ndarray) -> np.ndarray:
    """Predict every pixel as foreground."""
    height, width = image.shape[:2]
    return np.ones((height, width), dtype=np.uint8)

def predict_otsu(image, inverse=False):
    """Segment an RGB or grayscale image using Otsu's automatic thresholding."""
    if image.ndim == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        grayscale = image

    threshold_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    _, prediction = cv2.threshold(grayscale, 0, 1, threshold_type | cv2.THRESH_OTSU)

    return prediction

def prepare_kmeans_features(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image into flattened CIELAB pixel features."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")

    if image.size == 0:
        raise ValueError("The input image must not be empty.")

    if image.dtype != np.uint8:
        raise ValueError("Expected an image with dtype uint8.")

    normalized_image = image.astype(np.float32) / 255.0
    lab_image = cv2.cvtColor(normalized_image, cv2.COLOR_RGB2LAB)
    features = lab_image.reshape(-1, 3)

    return features

def cluster_kmeans_features(features: np.ndarray, seed: int = 42, attempts: int = 3, max_iterations: int = 100, epsilon: float = 0.1) -> tuple[float, np.ndarray, np.ndarray]:
    """Cluster pixel features into two groups using reproducible K-means."""
    if features.ndim != 2 or features.shape[1] !=3:
        raise ValueError("Expected features with shape (N, 3).")

    if features.shape[0] < 2:
        raise ValueError("K-means requires at least two observations.")

    if features.dtype != np.float32:
        raise ValueError("Expected features with dtype float32.")

    if not np.isfinite(features).all():
        raise ValueError("Features must contain only finite values.")

    if attempts < 1 or max_iterations < 1 or epsilon <= 0:
        raise ValueError("Invalid K-means optimization parameters.")

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, max_iterations, epsilon)

    cv2.setRNGSeed(seed)

    compactness, labels, centers = cv2.kmeans(features, 2, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)

    return compactness, labels.ravel(), centers

def select_foreground_cluster(labels: np.ndarray, centers: np.ndarray, strategy: str) -> int:
    """Select the foreground cluster using a deterministic selection strategy."""
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Expected a non-empty one-dimensional label array.")

    if centers.shape != (2, 3):
        raise ValueError("Expected two centers with three CIELAB features.")

    if not np.isfinite(centers).all():
        raise ValueError("Cluster centers must contain only finite values.")

    if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected integer cluster labels containing only 0 and 1.")

    cluster_sizes = np.bincount(labels, minlength=2)

    if np.any(cluster_sizes == 0):
        raise ValueError("Both clusters must contain at least one observation.")

    if strategy == "brighter":
        return int(np.argmax(centers[:, 0]))

    if strategy == "darker":
        return int(np.argmin(centers[:, 0]))

    if strategy == "smaller":
        return int(np.argmin(cluster_sizes))

    if strategy == "larger":
        return int(np.argmax(cluster_sizes))

    raise ValueError(f"Unknown foreground selection strategy: {strategy}")

def predict_kmeans(image: np.ndarray, strategy: str = "smaller", seed: int = 42, attempts: int = 3, max_iterations: int = 100, epsilon: float = 0.1) -> np.ndarray:
    """Predict a binary segmentation mask using CIELAB K-means clustering."""
    features = prepare_kmeans_features(image)
    _, labels, centers = cluster_kmeans_features(features, seed=seed, attempts=attempts, max_iterations=max_iterations, epsilon=epsilon)

    foreground_cluster = select_foreground_cluster(labels, centers, strategy)
    mask = (labels == foreground_cluster).astype(np.uint8)

    height, width = image.shape[:2]

    return mask.reshape(height, width)