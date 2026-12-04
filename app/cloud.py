"""Streamlit Community Cloud entry point."""

from pathlib import Path
import sys


PROJECT_DIR = str(Path(__file__).resolve().parent.parent)
# Streamlit can put app/ ahead of the repository root on its import path.
if PROJECT_DIR in sys.path:
    sys.path.remove(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

from app.app import main
from src.inference.release import CACHE_DIR


if __name__ == "__main__":
    main(directory=CACHE_DIR, download_models=True)
