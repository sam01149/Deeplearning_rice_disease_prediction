# Diagnosis Dini Penyakit Daun Padi

Proyek tugas besar Deep Learning untuk mengklasifikasikan penyakit daun padi dari foto menggunakan **transfer learning EfficientNetB0**, membandingkannya dengan CNN baseline, dan menyediakan prototipe Streamlit yang menampilkan prediksi serta tingkat keyakinan.

## Anggota dan jobdesk

| Anggota | Peran | Tanggung jawab |
|---|---|---|
| **Randy** | Data Engineer | Mengunduh dan memeriksa dataset; EDA dan distribusi kelas; menyusun split train/validasi/test tanpa kebocoran; preprocessing dan augmentasi; mendokumentasikan sumber serta lisensi dataset. |
| **Zildan** | Model Engineer 1 | Membangun CNN baseline dari nol; melatih dan menyimpan model; mencatat konfigurasi eksperimen dan artefak untuk evaluasi. |
| **Christoper** | Model Engineer 2 | Menyiapkan EfficientNetB0 pretrained; melatih classifier head dan melakukan fine-tuning; menyimpan model terbaik serta mendokumentasikan konfigurasi dan urutan label kelas. |
| **Afzal** | Evaluator | Menetapkan protokol evaluasi yang sama untuk kedua model; menjalankan minimal 3 seed; merangkum Accuracy, Precision, Recall, dan F1 (rerata dan simpangan baku); membuat confusion matrix, analisis galat, studi ablasi, dan Grad-CAM. |
| **Samuel** | System Engineer | Menyiapkan struktur repo dan dokumentasi; membangun aplikasi Streamlit; mengintegrasikan model dan hasil prediksi; menyiapkan instruksi menjalankan aplikasi dan video demo. |

Setiap anggota menulis bagian laporan yang sesuai dengan pekerjaannya. Semua anggota ikut meninjau hasil dan membantu memastikan notebook dapat dijalankan ulang.

## Dataset

- Sumber: [Rice Disease Dataset di Kaggle](https://www.kaggle.com/datasets/anshulm257/rice-disease-dataset)
- Data yang dipakai kedua model tercatat di [`data/splits.csv`](data/splits.csv). Ada 1.712 gambar dari 6 kelas, terdiri dari 1.435 latih, 140 validasi, dan 137 uji.
- Data olahan untuk eksperimen tersedia di `data/processed/rice_256/`. Simpan unduhan asli Kaggle di `data/raw/`. Lihat [panduan dataset](data/README.md).

## Metode yang direncanakan

- Resize gambar ke 224×224 dan lakukan preprocessing yang sesuai dengan model.
- Augmentasi data train: flip, rotasi, zoom, dan brightness. Data validasi dan test tidak diaugmentasi.
- **Baseline:** CNN sederhana yang dilatih dari awal.
- **Model usulan:** EfficientNetB0 pretrained dengan fine-tuning.
- **Evaluasi:** minimal 3 seed; Accuracy, Precision, Recall, F1; confusion matrix; studi ablasi; dan Grad-CAM.
- **Prototipe:** Streamlit untuk mengunggah atau mengambil foto, membandingkan prediksi dan skor model, serta membaca panduan pengamatan dan rujukannya.

> Prediksi prototipe membantu pemeriksaan awal. Konfirmasikan gejala dengan petugas pertanian sebelum memilih tindakan penanganan.

## Struktur repository

```text
.
├── app/
│   ├── app.py               # antarmuka Periksa daun padi
│   └── static/              # font lokal untuk demo
├── data/
│   ├── README.md
│   ├── raw/                 # data Kaggle lokal; tidak di-commit
│   └── processed/rice_256/  # citra olahan untuk eksperimen
├── docs/                    # catatan desain dan dokumentasi
├── models/                  # model terlatih lokal; tidak di-commit
├── notebooks/
│   ├── 01_eda_and_split.ipynb
│   ├── 02_cnn_baseline.ipynb
│   ├── 03_efficientnet.ipynb
│   └── 04_evaluation_and_gradcam.ipynb
├── reports/
│   └── figures/             # grafik dan visualisasi laporan
├── src/
│   ├── data/
│   ├── models/
│   ├── evaluation/
│   └── inference/
├── .gitignore
├── README.md
└── requirements.txt
```

Notebook evaluasi `04_evaluation_and_gradcam.ipynb` merupakan lokasi yang direncanakan untuk hasil Evaluator.

## Menjalankan aplikasi

Gunakan Python 3.13 seperti pada lingkungan uji. Unduh tiga artefak seed 42 dari [rilis model v1](https://github.com/sam01149/Deeplearning_rice_disease_prediction/releases/tag/model-artifacts-v1), lalu letakkan di folder `models/` dengan nama berikut.

| Berkas | Fungsi |
|---|---|
| [`cnn_baseline.keras`](https://github.com/sam01149/Deeplearning_rice_disease_prediction/releases/download/model-artifacts-v1/cnn_baseline.keras) | Bobot CNN Baseline. |
| [`efficientnet_b0_seed42.keras`](https://github.com/sam01149/Deeplearning_rice_disease_prediction/releases/download/model-artifacts-v1/efficientnet_b0_seed42.keras) | Bobot EfficientNetB0. |
| [`class_labels.json`](https://github.com/sam01149/Deeplearning_rice_disease_prediction/releases/download/model-artifacts-v1/class_labels.json) | Pemetaan enam label untuk kedua model. |

Jalankan perintah dari direktori akar repo.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
streamlit run app/app.py
```

Buka alamat lokal yang dicetak Streamlit atau [aplikasi publik](https://deeplearningricediseaseprediction.streamlit.app/). Pilih **Unggah foto** untuk berkas JPG atau PNG maksimal 10 MB. Pilih **Ambil foto** untuk menggunakan kamera dan izinkan akses kamera di browser. Setelah satu foto siap, pilih **Bandingkan model**. Untuk mencoba kasus saat prediksi berbeda, gunakan gambar [`IMG_20231014_173555.jpg`](data/processed/rice_256/Bacterial%20Leaf%20Blight/IMG_20231014_173555.jpg) dari split validasi.

Kedua kolom menampilkan prediksi dan skor model untuk foto tersebut. Bagian **Gejala dan saran awal** berisi ciri yang perlu diperiksa, kapan perlu berkonsultasi berdasarkan gejala di lapangan, dan tautan rujukan untuk tiap prediksi.

### Streamlit Community Cloud

Pilih `app/cloud.py` sebagai **Main file path**. Deployment mendukung Python 3.13 dan 3.14. `requirements.txt` memilih TensorFlow 2.21 untuk Python 3.13 dan TensorFlow 2.22 untuk Python 3.14. Ketika pengguna pertama kali membandingkan model, aplikasi mengambil ketiga berkas dari GitHub Release `model-artifacts-v1`, memverifikasi SHA-256, dan menyimpannya di direktori sementara layanan. Proses ini dapat diulang setelah server dimulai ulang.

## Reproduksibilitas dan kolaborasi

- Catat seed, versi library, hyperparameter, dan hasil setiap run.
- Pastikan urutan label kelas konsisten antara pelatihan, evaluasi, dan aplikasi.
- Jangan gunakan data test untuk memilih konfigurasi.
- Kerjakan perubahan pada branch masing-masing dan ajukan Pull Request sebelum menggabungkannya ke `main`.
- Jangan commit dataset, checkpoint besar, file rahasia, atau environment lokal.

## Referensi

- [Anshul M. — Rice Disease Dataset, Kaggle](https://www.kaggle.com/datasets/anshulm257/rice-disease-dataset)
- Tugas besar dan format laporan mengikuti dokumen instruksi mata kuliah Deep Learning.
