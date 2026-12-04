"""Inference with the two checkpoints prepared for the Streamlit demo."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data import data_utils


MODEL_DIR = data_utils.REPO_ROOT / "models"
MODEL_FILES = ("cnn_baseline.keras", "efficientnet_b0_seed42.keras")
LABEL_FILE = "class_labels.json"


class ModelArtifactError(Exception):
    """A required local checkpoint or label file could not be used."""


class PredictionError(Exception):
    """The models could not produce a usable prediction for the image."""


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float


@dataclass(frozen=True)
class RiceModels:
    cnn: Any
    efficientnet: Any
    labels: tuple[str, ...]

    def predict(self, image) -> tuple[Prediction, Prediction]:
        batch = data_utils.load_for_inference(image)
        try:
            return self._predict(self.cnn, batch), self._predict(self.efficientnet, batch)
        except (ValueError, RuntimeError) as exc:
            raise PredictionError("Kedua hasil belum bisa ditampilkan. Coba foto lain.") from exc

    def _predict(self, model, batch) -> Prediction:
        scores = np.asarray(model(batch, training=False))
        if scores.shape != (1, len(self.labels)) or not np.isfinite(scores).all():
            raise ValueError("Invalid model output shape or score")
        probabilities = scores[0]
        if np.any((probabilities < 0) | (probabilities > 1)) or not np.isclose(
            probabilities.sum(), 1.0, atol=1e-5
        ):
            raise ValueError("Expected six softmax scores")
        best = int(np.argmax(probabilities))
        return Prediction(self.labels[best], float(probabilities[best]))


def load_models(directory: Path = MODEL_DIR) -> RiceModels:
    required = (*MODEL_FILES, LABEL_FILE)
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ModelArtifactError("Berkas model belum tersedia: " + ", ".join(missing))

    labels = tuple(data_utils.CLASS_NAMES)
    try:
        saved_labels = json.loads((directory / LABEL_FILE).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ModelArtifactError("Berkas class_labels.json tidak dapat dibaca.") from exc
    if len(labels) != 6 or saved_labels != {str(i): name for i, name in enumerate(labels)}:
        raise ModelArtifactError("Urutan kelas di class_labels.json tidak cocok dengan proyek.")

    from tensorflow import keras

    loaded = []
    expected_input = (None, data_utils.IMG_SIZE, data_utils.IMG_SIZE, 3)
    for name in MODEL_FILES:
        try:
            model = keras.models.load_model(directory / name, compile=False, safe_mode=True)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            raise ModelArtifactError(f"Berkas {name} tidak dapat dimuat.") from exc
        if model.input_shape != expected_input or model.output_shape != (None, len(labels)):
            raise ModelArtifactError(f"Ukuran input atau jumlah keluaran pada {name} tidak cocok.")
        loaded.append(model)

    return RiceModels(loaded[0], loaded[1], labels)
