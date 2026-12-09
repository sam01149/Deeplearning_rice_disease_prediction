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
REPOSITORY_URL = "https://github.com/sam01149/Deeplearning_rice_disease_prediction"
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
ESCALATE_LABEL = "Konsultasikan dengan penyuluh atau petugas pertanian jika"


def format_score(score: float) -> str:
    return f"{score * 100:.1f}".replace(".", ",")


def model_result(model_name: str, prediction: Prediction) -> str:
    guidance = GUIDANCE[prediction.label]
    label = escape(guidance.label)
    score = format_score(prediction.score)
    steps = "".join(f"<li>{escape(step)}</li>" for step in guidance.steps)
    return f"""
      <section class="padi-model" aria-label="{model_name}">
        <p class="padi-model-name">{model_name}</p>
        <h3>{label}</h3>
        <div class="padi-score-row">
          <p class="padi-score-label">Skor model</p>
          <p class="padi-score">{score}%</p>
        </div>
        <meter class="padi-score-meter" min="0" max="1" value="{prediction.score}" aria-hidden="true"></meter>
        <p class="padi-sign"><strong>Cocokkan dengan daun Anda</strong> {escape(guidance.sign)}</p>
        <p class="padi-cause"><strong>{escape(guidance.cause)}</strong> · {escape(guidance.cause_note)}</p>
        <details class="padi-detail">
          <summary>Gejala dan saran awal</summary>
          <p class="padi-steps-title"><strong>Yang bisa diperiksa</strong></p>
          <ol class="padi-steps">{steps}</ol>
          <p class="padi-escalate"><strong>{ESCALATE_LABEL}</strong> {escape(guidance.escalate)}</p>
          <p class="padi-bring">Tunjukkan foto gejala dan catatan pengamatan saat berkonsultasi.</p>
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
    if not agree:
        heading = "Prediksi berbeda"
        lead = ("Kedua model memilih kategori yang berbeda. Cocokkan ciri di bawah "
                "dengan gejala pada daun Anda sebelum mengambil tindakan.")
    elif not certain:
        heading = "Keyakinan model rendah"
        lead = (f"Kedua model memilih kategori yang sama. Skor {weakest_name} "
                f"sebesar {format_score(weakest.score)}%. Periksa ciri pada daun sebelum bertindak.")
    else:
        heading = "Prediksi sama"
        lead = "Kedua model memilih kategori yang sama. Periksa kecocokannya dengan ciri pada daun."
    notice_style = "padi-notice padi-notice-agreement" if certain else "padi-notice"
    st.html(f"""
      <div class="{notice_style}" role="status">
        <strong>{heading}</strong>
        <p>{lead}</p>
      </div>
      <div class="padi-models" aria-label="Perbandingan prediksi">
        {model_result("CNN Baseline", cnn)}
        {model_result("EfficientNetB0", efficientnet)}
      </div>
      <p class="padi-explain">Skor berlaku untuk foto ini. Akurasi model diukur pada data uji
        dan dapat dilihat di tab <strong>Performa model</strong>.</p>
    """)


def show_inspection(directory: Path, *, download_models: bool):
    st.html("""
      <header class="padi-hero">
        <div class="padi-hero-copy">
          <h1>Periksa daun padi</h1>
          <p>Unggah atau ambil satu foto daun padi, lalu bandingkan prediksi CNN Baseline dan EfficientNetB0.</p>
          <a class="padi-hero-link" href="#padi-photo">Mulai pemeriksaan <span aria-hidden="true">↓</span></a>
        </div>
        <img class="padi-hero-image" src="app/static/rice-paddy.webp" alt="" width="1280" height="640">
      </header>
    """)

    with st.container(key="workspace"):
        photo_column, results_column = st.columns([4, 7], gap="medium")

    photo = None
    photo_identity = None
    with photo_column, st.container(key="photo_panel"):
        st.html("""
          <div class="padi-panel-heading" id="padi-photo" tabindex="-1">
            <h2 class="padi-panel-title">Foto daun</h2>
            <p>Gunakan foto yang terang, tajam, dan memperlihatkan gejala dengan jelas.</p>
          </div>
        """)
        mode = st.radio(
            "Sumber foto", ("Unggah foto", "Ambil foto"), horizontal=True,
            key="photo_mode", label_visibility="collapsed",
        )
        use_camera = mode == "Ambil foto"
        if use_camera:
            st.caption("Izinkan akses kamera dan arahkan ke daun. Jika kamera tidak tersedia, pilih Unggah foto.")
            upload = st.camera_input("Kamera daun padi", key="leaf_camera", label_visibility="collapsed")
        else:
            upload = st.file_uploader(
                "Pilih foto daun padi", type=("jpg", "jpeg", "png"), key="leaf_photo",
                label_visibility="collapsed",
            )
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
                photo_identity = (mode, sha256(upload.getbuffer()).hexdigest())
                if not use_camera:
                    with st.container(key="photo_preview"):
                        st.image(photo, caption="Foto yang akan dianalisis", width="stretch")
        compare = st.button("Bandingkan model", type="primary", disabled=photo is None, width="stretch")

    previous = st.session_state.get("leaf_comparison")
    if previous is not None and previous[0] != photo_identity:
        del st.session_state["leaf_comparison"]
        previous = None

    with results_column, st.container(key="results_panel"):
        st.html("""
          <div class="padi-panel-heading">
            <h2 class="padi-panel-title">Hasil perbandingan</h2>
            <p>Prediksi dan skor dari masing-masing model.</p>
          </div>
        """)
        if compare and photo is not None:
            st.session_state.pop("leaf_comparison", None)
            previous = None
            try:
                status = (
                    "Sedang menyiapkan model dan membandingkan hasil…"
                    if download_models else "Sedang membandingkan kedua model…"
                )
                with st.spinner(status):
                    previous = (photo_identity, predict_photo(photo, directory, download_models=download_models))
                st.session_state["leaf_comparison"] = previous
            except ModelArtifactError as exc:
                action = "Coba lagi sebentar lagi." if download_models else "Ikuti petunjuk model di README, lalu coba lagi."
                show_error(f"{exc} {action}")
            except PredictionError as exc:
                show_error(str(exc))
        if previous is not None:
            show_results(previous[1])
        elif not compare:
            if photo is None:
                title = "Belum ada hasil"
                message = "Tambahkan foto daun padi untuk mulai memeriksa."
            else:
                title = "Foto siap diperiksa"
                message = "Pilih Bandingkan model untuk melihat prediksi."
            st.html(f"""
              <div class="padi-empty" role="status">
                <strong>{title}</strong>
                <p>{message}</p>
              </div>
            """)


def main(*, directory: Path = MODEL_DIR, download_models: bool = False):
    st.set_page_config(page_title="Periksa daun padi", layout="wide")
    st.html(APP_DIR / "styles.css")
    with st.container(key="padi_navigation", gap=None):
        st.html(f"""
          <header class="padi-masthead" id="padi-top" tabindex="-1">
            <div class="padi-brand">
              <span class="padi-brand-mark" aria-hidden="true"></span>
              <span>Periksa Daun Padi</span>
            </div>
            <a class="padi-repository" href="{REPOSITORY_URL}"
               target="_blank" rel="noopener noreferrer">GitHub <span aria-hidden="true">↗</span></a>
          </header>
        """)
        inspection, performance = st.tabs(["Periksa daun", "Performa model"])
        with inspection:
            show_inspection(directory, download_models=download_models)
        with performance:
            st.html(APP_DIR / "performance.html")
    st.html(f"""
      <footer class="padi-footer">
        <div class="padi-footer-content">
          <div>
            <strong>Tugas Besar Deep Learning · Tim 2</strong>
            <p>Prototipe pemeriksaan awal. Pertimbangkan gejala di lapangan saat menentukan penanganan.</p>
          </div>
          <nav aria-label="Tautan proyek">
            <a href="{REPOSITORY_URL}" target="_blank" rel="noopener noreferrer">Repositori proyek ↗</a>
            <a href="#padi-top">Ke atas ↑</a>
          </nav>
        </div>
      </footer>
    """)


if __name__ == "__main__":
    main()
