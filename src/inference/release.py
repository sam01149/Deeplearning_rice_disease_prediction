"""Provision the pinned public model release for the hosted app."""

from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from threading import Lock
from urllib.request import urlopen

from src.inference.rice import ModelArtifactError


RELEASE = "model-artifacts-v1"
RELEASE_URL = (
    "https://github.com/sam01149/Deeplearning_rice_disease_prediction/releases/download/"
    f"{RELEASE}/"
)
CACHE_DIR = Path(gettempdir()) / "periksa-daun-padi" / RELEASE
ASSETS = {
    "cnn_baseline.keras": (
        14637022, "71685d9c7cfc8616f1e152f44d5fba85cbe23f68f32d4fffe120856ff227a921"
    ),
    "efficientnet_b0_seed42.keras": (
        40292984, "6ab06510386ef4cb53b2a8c2c1ea1f23bdcc6b131b05dcabf50ddaab00c88583"
    ),
    "class_labels.json": (
        149, "1d98253c2c727ddb8663263a902f38b44a25f6c853c695088f4bafdba468d051"
    ),
}
_download_lock = Lock()


def _download_asset(target: Path, expected_size: int, expected_digest: str) -> None:
    downloaded = 0
    digest = sha256()
    with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as output:
        temporary = Path(output.name)
    try:
        with urlopen(RELEASE_URL + target.name, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                downloaded += len(chunk)
                if downloaded > expected_size:
                    break
                output.write(chunk)
                digest.update(chunk)
        if downloaded != expected_size or digest.hexdigest() != expected_digest:
            raise ModelArtifactError(f"Berkas {target.name} tidak cocok dengan versi rilis.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_release(directory: Path) -> None:
    with _download_lock:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            for name, (size, digest) in ASSETS.items():
                path = directory / name
                if not path.is_file() or path.stat().st_size != size:
                    _download_asset(path, size, digest)
        except (OSError, HTTPException) as exc:
            raise ModelArtifactError("Berkas model belum dapat diunduh dari GitHub.") from exc
