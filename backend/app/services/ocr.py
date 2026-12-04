import logging
import os
import threading

import cv2
import numpy as np

from . import digit_model
from .digit_model import normalize, predict_proba

logger = logging.getLogger(__name__)

# Predictions at or below this confidence are treated as empty
CONFIDENCE_THRESHOLD = 0.95

MODEL_PATH = digit_model.MODEL_PATH

_model = None
_model_lock = threading.Lock()


def get_model():
    """Load the weights once. Raises FileNotFoundError if they are missing."""
    global _model
    with _model_lock:
        if _model is None:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(
                    f"Digit model not found at {MODEL_PATH}. "
                    "Run 'python -m app.services.train_cnn' from backend/."
                )
            _model = digit_model.load_weights(MODEL_PATH)
    return _model


def recognize_digits_parallel(cells):
    """
    Recognizes digits from multiple cells using batch inference.
    Takes (row, col, image) tuples and returns a 9x9 board.
    """
    results = [0] * 81

    if cells:
        weights = get_model()
        images = np.array([normalize(cv2.resize(img, (28, 28))) for _, _, img in cells])
        probabilities = predict_proba(weights, images)
        predicteds = probabilities.argmax(axis=1)
        confidences = probabilities.max(axis=1)

        for i, (r, c, _) in enumerate(cells):
            digit = int(predicteds[i]) + 1
            conf = float(confidences[i])
            if conf > CONFIDENCE_THRESHOLD:
                logger.debug("Cell %d,%d predicted %d (confidence %.4f)", r, c, digit, conf)
                results[r * 9 + c] = digit
            else:
                logger.debug("Cell %d,%d rejected: %d (confidence %.4f)", r, c, digit, conf)

    # Reshape back to 9x9 board
    return [results[i:i + 9] for i in range(0, 81, 9)]
