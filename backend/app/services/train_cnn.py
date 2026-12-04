"""
Train the digit model on printed digits (Chars74K) mixed with handwriting (MNIST).

Run from backend/:  python -m app.services.train_cnn
"""
import os
import random
import tarfile

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from .digit_model import MEAN, MODEL_PATH, NUM_CLASSES, STD, WEIGHT_NAMES, normalize
from .image_processor import clean_cell

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data"))
CHARS74K_DIR = os.path.join(DATA_DIR, "chars74k")
CHARS74K_ARCHIVE = os.path.join(CHARS74K_DIR, "EnglishFnt.tgz")
CHARS74K_URL = "https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/EnglishFnt.tgz"

# Chars74K folder Sample001 is "0", so Sample002..Sample010 are the digits 1-9
SAMPLE_DIRS = {digit: f"English/Fnt/Sample{digit + 1:03d}" for digit in range(1, 10)}

VARIANTS_PER_GLYPH = 6
EPOCHS = 10
SEED = 0



class DigitCNN(nn.Module):
    """Training-time definition. digit_model.predict_proba must match its forward pass."""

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


def save_weights(model, path=MODEL_PATH):
    """Save the weights as NumPy arrays, the format the app loads."""
    state = model.cpu().state_dict()
    np.savez(path, **{name: state[name].numpy() for name in WEIGHT_NAMES})


def extract_chars74k():
    """Extract only the folders for digits 1-9 from the downloaded archive."""
    if all(os.path.isdir(os.path.join(CHARS74K_DIR, d)) for d in SAMPLE_DIRS.values()):
        return
    if not os.path.exists(CHARS74K_ARCHIVE):
        raise FileNotFoundError(f"Download {CHARS74K_URL} to {CHARS74K_ARCHIVE} first.")

    prefixes = tuple(d + "/" for d in SAMPLE_DIRS.values())
    with tarfile.open(CHARS74K_ARCHIVE) as archive:
        members = [m for m in archive.getmembers() if m.name.startswith(prefixes)]
        archive.extractall(CHARS74K_DIR, members=members, filter="data")


def make_cell(glyph, rng):
    """
    Turn a Chars74K glyph (black on white) into a fake Sudoku cell crop with
    random size, position, rotation, stroke thickness, blur and noise.
    """
    ys, xs = np.where(glyph < 128)
    glyph = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Stroke thickness: erode darkens (thicker), dilate lightens (thinner)
    thickness = rng.choice(["thicker", "same", "same", "thinner"])
    glyph = cv2.copyMakeBorder(glyph, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    if thickness == "thicker":
        glyph = cv2.erode(glyph, np.ones((3, 3), np.uint8))
    elif thickness == "thinner":
        glyph = cv2.dilate(glyph, np.ones((2, 2), np.uint8))

    # Compose on a large canvas, then shrink to a realistic cell size
    size = 128
    height = int(size * rng.uniform(0.40, 0.62))
    width = max(1, min(int(glyph.shape[1] * height / glyph.shape[0]), int(size * 0.6)))
    glyph = cv2.resize(glyph, (width, height), interpolation=cv2.INTER_AREA)

    canvas = np.full((size, size), 255, np.uint8)
    y = (size - height) // 2 + rng.randint(-6, 6)
    x = (size - width) // 2 + rng.randint(-8, 8)
    canvas[y:y + height, x:x + width] = glyph

    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-6, 6), 1.0)
    canvas = cv2.warpAffine(canvas, matrix, (size, size), borderValue=255)

    cell_size = rng.randint(24, 80)
    canvas = cv2.resize(canvas, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)

    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(0, 6), canvas.shape)
    return np.clip(canvas + noise, 0, 255).astype(np.uint8)


def load_printed(seed=SEED):
    """
    Return (train, test) TensorDatasets of printed digits. Every sample goes
    through clean_cell, so it matches what the scanner feeds the model. Every
    tenth font image is held out for testing.
    """
    extract_chars74k()
    rng = random.Random(seed)
    splits = {"train": ([], []), "test": ([], [])}

    for digit, folder in SAMPLE_DIRS.items():
        folder = os.path.join(CHARS74K_DIR, folder)
        for index, name in enumerate(sorted(os.listdir(folder))):
            glyph = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
            split = "test" if index % 10 == 0 else "train"
            images, labels = splits[split]
            for _ in range(VARIANTS_PER_GLYPH if split == "train" else 1):
                cleaned = clean_cell(make_cell(glyph, rng))
                if cleaned is not None:
                    images.append(normalize(cleaned))
                    labels.append(digit - 1)

    return tuple(
        torch.utils.data.TensorDataset(
            torch.from_numpy(np.array(images)).unsqueeze(1),
            torch.tensor(labels),
        )
        for images, labels in (splits["train"], splits["test"])
    )


def load_mnist(train):
    """MNIST digits 1-9, labelled 0-8 to match the model's outputs."""
    steps = [transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))]
    if train:
        steps.insert(0, transforms.RandomAffine(degrees=6, translate=(0.07, 0.07), scale=(0.9, 1.1)))

    dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=train,
        download=True,
        transform=transforms.Compose(steps),
        # A tensor, like the printed labels, so mixed batches can be stacked
        target_transform=lambda digit: torch.tensor(digit - 1),
    )
    keep = torch.nonzero(dataset.targets != 0).flatten().tolist()
    return torch.utils.data.Subset(dataset, keep)


def accuracy(model, dataset, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, labels in torch.utils.data.DataLoader(dataset, batch_size=256):
            predicted = model(inputs.to(device)).argmax(dim=1).cpu()
            correct += (predicted == labels).sum().item()
    return correct / len(dataset)


def train_and_save_model(model_path=MODEL_PATH):
    torch.manual_seed(SEED)

    print("Loading printed digits (Chars74K) and MNIST...")
    printed_train, printed_test = load_printed()
    mnist_train, mnist_test = load_mnist(train=True), load_mnist(train=False)
    print(f"Training samples: {len(printed_train)} printed, {len(mnist_train)} handwritten")

    trainloader = torch.utils.data.DataLoader(
        torch.utils.data.ConcatDataset([printed_train, mnist_train]),
        batch_size=64,
        shuffle=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch + 1}, Loss: {running_loss / len(trainloader):.4f}", flush=True)

    print(f"Held-out accuracy, printed: {accuracy(model, printed_test, device):.4f}")
    print(f"Held-out accuracy, MNIST: {accuracy(model, mnist_test, device):.4f}")

    print(f"Saving model to {model_path}...")
    save_weights(model, model_path)
    print("Training complete.")


if __name__ == "__main__":
    train_and_save_model()
