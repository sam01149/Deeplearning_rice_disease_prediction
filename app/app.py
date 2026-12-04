"""Streamlit prototype for comparing predictions on one rice-leaf photo."""

from hashlib import sha256
from html import escape
from pathlib import Path
import sys
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = str(APP_DIR.parent)
# The installed Streamlit launcher adds app/, so make the shared src/ package discoverable.
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.inference.rice import (
    LABEL_FILE,
    MODEL_DIR,
    MODEL_FILES,
    ModelArtifactError,
    Prediction,
    PredictionError,
    load_models,
)
from src.rice_guidance import GUIDANCE


@st.cache_resource(show_spinner=False)
def cached_models(directory: Path, revisions: tuple):
    return load_models(directory)


def predict_photo(photo: Image.Image) -> tuple[Prediction, Prediction]:
    paths = [MODEL_DIR / name for name in (*MODEL_FILES, LABEL_FILE)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise ModelArtifactError("Berkas model belum tersedia: " + ", ".join(missing))
    try:
        revisions = tuple((info.st_mtime_ns, info.st_size) for info in (p.stat() for p in paths))
    except OSError as exc:
        raise ModelArtifactError("Berkas model tidak dapat diakses.") from exc
    return cached_models(MODEL_DIR, revisions).predict(photo)


def read_photo(upload) -> Image.Image:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(upload) as original:
            if original.format not in {"JPEG", "PNG"}:
                raise ValueError("Format foto tidak didukung. Pilih berkas JPG atau PNG.")
            return ImageOps.exif_transpose(original).convert("RGB")


def show_error(message):
    st.html(f'<div class="padi-error" role="alert">{escape(message)}</div>')


def model_result(model_name: str, prediction: Prediction) -> str:
    guidance = GUIDANCE[prediction.label]
    label = escape(guidance.label)
    score = f"{prediction.score * 100:.1f}".replace(".", ",")
    return f"""
      <section class="padi-model" aria-label="{model_name}">
        <p class="padi-model-name">{model_name}</p>
        <h3>{label}</h3>
        <p class="padi-score">{score}%</p>
        <p class="padi-score-label">Skor model</p>
        <details class="padi-detail">
          <summary>Gejala dan saran awal</summary>
          <p>{escape(guidance.note)}</p>
          <a href="{escape(guidance.source_url)}" target="_blank" rel="noopener noreferrer">
            {escape(guidance.source_name)}
          </a>
        </details>
      </section>
    """


def show_results(predictions: tuple[Prediction, Prediction]):
    cnn, efficientnet = predictions
    if cnn.label != efficientnet.label:
        st.html("""
          <div class="padi-notice" role="status">
            <strong>Prediksi berbeda</strong>
            <p>Cek gejala pada daun atau konsultasikan dengan penyuluh sebelum menentukan penanganan.</p>
          </div>
        """)
    st.html(f"""
      <div class="padi-models" aria-label="Perbandingan prediksi">
        {model_result("CNN Baseline", cnn)}
        {model_result("EfficientNetB0", efficientnet)}
      </div>
    """)
    st.html('<p class="padi-explain">Skor berlaku untuk prediksi pada foto ini. '
            'Akurasi tiap model dihitung terpisah pada data uji.</p>')


def main():
    st.set_page_config(page_title="Periksa daun padi", layout="wide")
    st.html(APP_DIR / "styles.css")
    st.html("""
      <header class="padi-masthead">
        <strong>Tugas Besar Deep Learning</strong>
        <a href="https://github.com/sam01149/Deeplearning_rice_disease_prediction"
           target="_blank" rel="noopener noreferrer">Repositori GitHub</a>
      </header>
      <div class="padi-intro">
        <h1>Periksa daun padi</h1>
        <p>Unggah satu foto daun untuk membandingkan prediksi CNN Baseline dan EfficientNetB0.</p>
      </div>
    """)

    with st.container(key="workspace"):
        photo_column, results_column = st.columns([4, 7], gap="medium")

    photo = None
    digest = None
    with photo_column, st.container(key="photo_panel", border=True):
        st.html('<h2 class="padi-panel-title">Foto daun</h2>')
        upload = st.file_uploader("Pilih foto daun padi", type=("jpg", "jpeg", "png"), key="leaf_photo")
        if upload:
            try:
                photo = read_photo(upload)
            except (Image.DecompressionBombError, Image.DecompressionBombWarning):
                show_error("Dimensi foto terlalu besar. Pilih foto dengan resolusi lebih rendah.")
            except (UnidentifiedImageError, OSError, SyntaxError):
                show_error("Foto tidak bisa dibuka. Coba pilih foto lain.")
            except ValueError as exc:
                show_error(str(exc))
            if photo is not None:
                digest = sha256(upload.getbuffer()).hexdigest()
                with st.container(key="photo_preview"):
                    st.image(photo, caption="Foto yang akan dianalisis", width="stretch")
        compare = st.button("Bandingkan model", type="primary", disabled=photo is None)

    previous = st.session_state.get("leaf_comparison")
    if previous is not None and previous[0] != digest:
        del st.session_state["leaf_comparison"]
        previous = None

    with results_column, st.container(key="results_panel", border=True):
        st.html('<h2 class="padi-panel-title">Hasil perbandingan</h2>')
        if compare and photo is not None:
            st.session_state.pop("leaf_comparison", None)
            previous = None
            try:
                with st.spinner("Sedang membandingkan kedua model…"):
                    previous = (digest, predict_photo(photo))
                st.session_state["leaf_comparison"] = previous
            except ModelArtifactError as exc:
                show_error(f"{exc} Ikuti petunjuk model di README, lalu coba lagi.")
            except PredictionError as exc:
                show_error(str(exc))
        if previous is not None:
            show_results(previous[1])
        elif not compare:
            message = "Pilih satu foto daun untuk memulai." if photo is None else "Foto siap. Pilih Bandingkan model."
            st.html(f'<p class="padi-explain" role="status">{message}</p>')


if __name__ == "__main__":
    main()
