"""The NumPy forward pass used by the app must match the PyTorch model used for training."""
import os

import numpy as np
import pytest

from app.services import digit_model

torch = pytest.importorskip("torch", reason="PyTorch is only installed for training")

from app.services.train_cnn import DigitCNN  # noqa: E402  (needs torch)


@pytest.mark.skipif(not os.path.exists(digit_model.MODEL_PATH), reason="digit model not trained")
def test_numpy_matches_pytorch():
    weights = digit_model.load_weights()
    model = DigitCNN()
    model.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()})
    model.eval()

    images = np.random.default_rng(0).normal(size=(64, 28, 28)).astype(np.float32)
    with torch.no_grad():
        expected = torch.softmax(model(torch.from_numpy(images)[:, None]), dim=1).numpy()

    actual = digit_model.predict_proba(weights, images)

    np.testing.assert_allclose(actual, expected, atol=1e-5)
