import numpy as np

def predict_all_background(image: np.ndarray) -> np.ndarray:
    """Predict every pixel as background."""
    height, width = image.shape[:2]
    return np.zeros((height, width), dtype=np.uint8)

def predict_all_foreground(image: np.ndarray) -> np.ndarray:
    """Predict every pixel as foreground."""
    height, width = image.shape[:2]
    return np.ones((height, width), dtype=np.uint8)