"""Vercel entrypoint: exposes the Flask app as `app`."""
import os
import sys

# The app's modules import each other as `app.…` from inside backend/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))

from main import create_app  # noqa: E402

app = create_app()
