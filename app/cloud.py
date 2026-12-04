"""Streamlit Community Cloud entry point."""

from app import main
from src.inference.release import CACHE_DIR


main(directory=CACHE_DIR, download_models=True)
