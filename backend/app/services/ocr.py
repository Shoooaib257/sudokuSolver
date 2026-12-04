import logging
import os
import threading

import cv2
import numpy as np
import torch

from .digit_model import MODEL_PATH, DigitCNN, normalize

logger = logging.getLogger(__name__)

# Predictions at or below this confidence are treated as empty
CONFIDENCE_THRESHOLD = 0.95

_model = None
_model_lock = threading.Lock()
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model():
    """Load the model once. Raises FileNotFoundError if the weights are missing."""
    global _model
    with _model_lock:
        if _model is None:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(
                    f"Digit model not found at {MODEL_PATH}. "
                    "Run 'python -m app.services.train_cnn' from backend/."
                )
            model = DigitCNN().to(_device)
            model.load_state_dict(torch.load(MODEL_PATH, map_location=_device, weights_only=True))
            model.eval()
            _model = model
    return _model


def recognize_digits_parallel(cells):
    """
    Recognizes digits from multiple cells using batch inference.
    Takes (row, col, image) tuples and returns a 9x9 board.
    """
    results = [0] * 81

    if cells:
        model = get_model()
        images = [normalize(cv2.resize(img, (28, 28))) for _, _, img in cells]
        batch_tensor = torch.FloatTensor(np.array(images)).unsqueeze(1).to(_device)

        with torch.no_grad():
            outputs = model(batch_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicteds = torch.max(probabilities, 1)

        for i, (r, c, _) in enumerate(cells):
            digit = predicteds[i].item() + 1
            conf = confidences[i].item()
            if conf > CONFIDENCE_THRESHOLD:
                logger.debug("Cell %d,%d predicted %d (confidence %.4f)", r, c, digit, conf)
                results[r * 9 + c] = int(digit)
            else:
                logger.debug("Cell %d,%d rejected: %d (confidence %.4f)", r, c, digit, conf)

    # Reshape back to 9x9 board
    return [results[i:i + 9] for i in range(0, 81, 9)]
