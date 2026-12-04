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
from src.inference.release import prepare_release
from src.rice_guidance import GUIDANCE


@st.cache_resource(show_spinner=False)
def cached_models(directory: Path, revisions: tuple):
    return load_models(directory)


def predict_photo(
    photo: Image.Image, directory: Path = MODEL_DIR, *, download_models: bool = False
) -> tuple[Prediction, Prediction]:
    if download_models:
        prepare_release(directory)
    paths = [directory / name for name in (*MODEL_FILES, LABEL_FILE)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise ModelArtifactError("Berkas model belum tersedia: " + ", ".join(missing))
    try:
        revisions = tuple((info.st_mtime_ns, info.st_size) for info in (p.stat() for p in paths))
    except OSError as exc:
        raise ModelArtifactError("Berkas model tidak dapat diakses.") from exc
    return cached_models(directory, revisions).predict(photo)


def read_photo(upload) -> Image.Image:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(upload) as original:
            if original.format not in {"JPEG", "PNG"}:
                raise ValueError("Format foto tidak didukung. Pilih berkas JPG atau PNG.")
            return ImageOps.exif_transpose(original).convert("RGB")


def show_error(message):
    st.html(f'<div class="padi-error" role="alert">{escape(message)}</div>')


CONFIDENT_SCORE = 0.80
ESCALATE_LABEL = "Temui pihak terkait (petugas pertanian, kader, atau ketua kelompok tani) jika:"


def format_score(score: float) -> str:
    return f"{score * 100:.1f}".replace(".", ",")


def model_result(model_name: str, prediction: Prediction, uncertain: bool) -> str:
    guidance = GUIDANCE[prediction.label]
    label = escape(guidance.label)
    score = format_score(prediction.score)
    steps = "".join(f"<li>{escape(step)}</li>" for step in guidance.steps)
    badge_text = "Perlu dipastikan dulu" if uncertain else escape(guidance.urgency)
    badge_class = "padi-urgency is-uncertain" if uncertain else "padi-urgency"
    return f"""
      <section class="padi-model" aria-label="{model_name}">
        <p class="padi-model-name">{model_name}</p>
        <h3>{label}</h3>
        <p class="padi-score">{score}%</p>
        <p class="padi-score-label">Skor model</p>
        <p class="{badge_class}">{badge_text}</p>
        <p class="padi-sign"><strong>Cocokkan dengan daun Anda:</strong> {escape(guidance.sign)}</p>
        <p class="padi-cause"><strong>{escape(guidance.cause)}</strong> · {escape(guidance.cause_note)}</p>
        <details class="padi-detail">
          <summary>Gejala dan saran awal</summary>
          <p class="padi-steps-title"><strong>Langkah hari ini</strong></p>
          <ol class="padi-steps">{steps}</ol>
          <p class="padi-escalate"><strong>{ESCALATE_LABEL}</strong> {escape(guidance.escalate)}</p>
          <p class="padi-bring">Bawa 2–3 daun bergejala di dalam kantong plastik.</p>
          <p class="padi-source"><span>Sumber</span>
            <a href="{escape(guidance.source_url)}" target="_blank" rel="noopener noreferrer">
              {escape(guidance.source_name)}
            </a>
          </p>
        </details>
      </section>
    """


def show_results(predictions: tuple[Prediction, Prediction]):
    cnn, efficientnet = predictions
    models = (("CNN Baseline", cnn), ("EfficientNetB0", efficientnet))
    weakest_name, weakest = min(models, key=lambda item: item[1].score)
    agree = cnn.label == efficientnet.label
    certain = agree and weakest.score >= CONFIDENT_SCORE
    if not certain:
        if agree:
            heading = "Keyakinan model rendah"
            lead = (f"Kedua model sepakat pada {escape(GUIDANCE[cnn.label].label)}, "
                    f"tetapi skor terendah baru {format_score(weakest.score)}%.")
        else:
            heading = "Prediksi berbeda"
            lead = ("Kedua model menunjuk penyakit yang berbeda dan skor "
                    f"{weakest_name} masih {format_score(weakest.score)}%.")
        st.html(f"""
          <div class="padi-notice" role="status">
            <strong>{heading}</strong>
            <p>{lead} Pastikan terlebih dahulu: cocokkan ciri di bawah dengan daun Anda
               sebelum bertindak.</p>
          </div>
        """)
    st.html(f"""
      <div class="padi-models" aria-label="Perbandingan prediksi">
        {model_result("CNN Baseline", cnn, not certain)}
        {model_result("EfficientNetB0", efficientnet, not certain)}
      </div>
    """)
    st.html('<p class="padi-explain">Skor berlaku untuk prediksi pada foto ini. '
            'Akurasi tiap model dihitung terpisah pada data uji.</p>')


def main(*, directory: Path = MODEL_DIR, download_models: bool = False):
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
                status = (
                    "Sedang menyiapkan model dan membandingkan hasil…"
                    if download_models else "Sedang membandingkan kedua model…"
                )
                with st.spinner(status):
                    previous = (digest, predict_photo(photo, directory, download_models=download_models))
                st.session_state["leaf_comparison"] = previous
            except ModelArtifactError as exc:
                action = "Coba lagi sebentar lagi." if download_models else "Ikuti petunjuk model di README, lalu coba lagi."
                show_error(f"{exc} {action}")
            except PredictionError as exc:
                show_error(str(exc))
        if previous is not None:
            show_results(previous[1])
        elif not compare:
            message = "Pilih satu foto daun untuk memulai." if photo is None else "Foto siap. Pilih Bandingkan model."
            st.html(f'<p class="padi-explain" role="status">{message}</p>')


if __name__ == "__main__":
    main()
