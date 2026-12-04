"""Digit CNN architecture and input format, shared by training and inference."""
import os

import torch.nn as nn

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digit_model.pth")

# MNIST normalisation constants
MEAN = 0.1307
STD = 0.3081

# One output per digit 1-9; output index i means digit i + 1
NUM_CLASSES = 9


def normalize(img):
    """Scale a 28x28 uint8 image (white digit on black) to the model's input range."""
    return (img.astype("float32") / 255.0 - MEAN) / STD


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, NUM_CLASSES)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
