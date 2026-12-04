"""Scan a hand-labelled puzzle image and require every cell to be correct."""
import json
import os

import pytest

from app.services.digit_model import MODEL_PATH
from main import create_app

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

pytestmark = pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="digit model not trained")


def test_scan_sample_image():
    with open(os.path.join(DATA_DIR, "sample_sudoku.json")) as f:
        expected = json.load(f)

    client = create_app().test_client()
    with open(os.path.join(DATA_DIR, expected["image"]), "rb") as image:
        response = client.post("/api/sudoku/scan", data={"image": (image, expected["image"])})

    assert response.status_code == 200, response.get_json()
    assert response.get_json()["board"] == expected["board"]
