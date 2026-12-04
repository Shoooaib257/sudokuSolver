"""
The digit model's input format and a NumPy implementation of its forward pass.

Inference needs only NumPy, so the deployed app doesn't have to ship PyTorch.
The PyTorch definition used for training lives in train_cnn.py, and its
weights are saved to MODEL_PATH with the same parameter names used here.
"""
import os

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digit_model.npz")

# MNIST normalisation constants
MEAN = 0.1307
STD = 0.3081

# One output per digit 1-9; output index i means digit i + 1
NUM_CLASSES = 9

WEIGHT_NAMES = (
    "conv1.weight", "conv1.bias",
    "conv2.weight", "conv2.bias",
    "fc1.weight", "fc1.bias",
    "fc2.weight", "fc2.bias",
)


def normalize(img):
    """Scale a 28x28 uint8 image (white digit on black) to the model's input range."""
    return (img.astype("float32") / 255.0 - MEAN) / STD


def load_weights(path=MODEL_PATH):
    """Read the saved weights into a dict of float32 arrays."""
    with np.load(path) as saved:
        return {name: saved[name].astype(np.float32) for name in WEIGHT_NAMES}


def _conv3x3(x, weight, bias):
    """3x3 convolution with padding 1. x: (N, C, H, W); weight: (out, C, 3, 3)."""
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
    return np.einsum("nchwij,ocij->nohw", windows, weight, optimize=True) + bias[None, :, None, None]


def _relu_pool(x):
    """ReLU, then 2x2 max pooling with stride 2."""
    x = np.maximum(x, 0)
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def predict_proba(weights, images):
    """
    Digit probabilities for a batch of normalized 28x28 images, shape (N, 28, 28).
    Returns (N, NUM_CLASSES); column i is the probability of digit i + 1.
    Matches DigitCNN in train_cnn.py in eval mode.
    """
    x = images.astype(np.float32)[:, None, :, :]
    x = _relu_pool(_conv3x3(x, weights["conv1.weight"], weights["conv1.bias"]))
    x = _relu_pool(_conv3x3(x, weights["conv2.weight"], weights["conv2.bias"]))
    x = x.reshape(len(x), -1)  # channel, row, column order, like torch's view()
    x = np.maximum(x @ weights["fc1.weight"].T + weights["fc1.bias"], 0)
    logits = x @ weights["fc2.weight"].T + weights["fc2.bias"]

    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)
