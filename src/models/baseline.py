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