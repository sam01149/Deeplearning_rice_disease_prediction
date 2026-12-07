# Logbook Tugas Besar Deep Learning

## 4 Desember 2026 — Brief awal proyek

**Topik:** Klasifikasi Penyakit Daun Padi Berbasis Transfer Learning EfficientNet untuk Sistem Diagnosis Dini Petani.

**Repositori:** [sam01149/Deeplearning_rice_disease_prediction](https://github.com/sam01149/Deeplearning_rice_disease_prediction)

### Masalah dan solusi

Petani mengenali penyakit daun padi melalui pengamatan visual atau dengan menunggu penyuluh. Prosesnya bisa lambat dan menghasilkan diagnosis yang keliru sehingga pemilihan pestisida kurang tepat. Proyek ini mengusulkan diagnosis dini dari foto daun yang diambil dengan ponsel.

### Dataset dan pra-pemrosesan

- Brief awal menyebut 3.829 gambar dengan distribusi seimbang pada enam kelas, yaitu lima penyakit dan satu kelas daun sehat. Verifikasi jumlah gambar dan distribusi kelas saat EDA. [Rice Disease Dataset di Kaggle](https://www.kaggle.com/datasets/anshulm257/rice-disease-dataset)
- Gunakan pembagian 70% data latih, 15% validasi, dan 15% uji. Pakai pembagian yang sama untuk kedua model.
- Ubah ukuran gambar menjadi 224 × 224 piksel dan terapkan normalisasi sesuai kebutuhan model. Terapkan flip, rotasi, zoom, dan penyesuaian kecerahan hanya pada data latih.

### Model dan evaluasi

- **Baseline:** CNN sederhana yang dilatih dari awal.
- **Model usulan:** EfficientNetB0 pretrained dengan fine-tuning.
- Latih setiap model tiga kali dengan seed berbeda. Laporkan Accuracy, Precision, Recall, dan F1. Sertakan studi ablasi, confusion matrix, dan Grad-CAM.

### Prototipe dan dampak yang diharapkan

Prototipe Streamlit menerima unggahan foto daun dan menampilkan prediksi nama penyakit atau status daun sehat, tingkat keyakinan, serta saran penanganan.

Targetnya adalah mempercepat diagnosis awal dari hitungan hari menjadi detik, menghemat penggunaan pestisida, dan membantu penyuluh melayani lebih banyak petani.

### Pembagian peran

| Anggota | Peran | Tanggung jawab |
| --- | --- | --- |
| Randy | Data Engineer | Dataset, EDA, pembagian data, dan augmentasi. |
| Zildan | Model Engineer 1 | CNN baseline. |
| Christoper | Model Engineer 2 | EfficientNetB0 dan fine-tuning. |
| Afzal | Evaluator | Metrik, tiga seed, studi ablasi, confusion matrix, dan Grad-CAM. |
| Samuel | System Engineer | Aplikasi Streamlit, repositori GitHub, dan video demo. |

## Catatan lanjutan

### 4 Desember 2026 — Audit kesiapan System Engineering

Audit GitHub mencakup empat branch, riwayat commit, PR #1–#4 beserta komentar dan berkasnya, Issues, tags, Releases, serta Actions. Snapshot `main` yang diperiksa adalah `abde93e`. Notebook, konfigurasi, dan log pelatihan kedua model sudah digabung. Folder `app/`, `src/inference/`, dan `src/evaluation/` masih berisi `.gitkeep`. Repo juga belum memuat `requirements.txt`, panduan menjalankan aplikasi yang bisa diuji dari salinan baru, atau video demo. Bobot `.keras` disimpan di Google Drive sesuai aturan `.gitignore` repo. [GitHub `main`](https://github.com/sam01149/Deeplearning_rice_disease_prediction/tree/abde93e89497081247d2248780a15a3e35c30a64)

| Model | Artefak untuk prototipe | Bukti |
| --- | --- | --- |
| CNN baseline | `cnn_baseline.keras` | SHA-256 sama dengan `cnn_baseline_seed42.keras`. Urutan label tercantum di konfigurasi seed 42. [PR #3](https://github.com/sam01149/Deeplearning_rice_disease_prediction/pull/3) · [Folder CNN](https://drive.google.com/drive/folders/1CcY5M1v1M-cpPRO7pKgk4NMfKYMrR8ZD?usp=sharing) |
| EfficientNetB0 | `efficientnet_b0_seed42.keras` dan `class_labels.json` | Seed 42 direkomendasikan untuk prototipe di notebook dan PR. Folder juga memuat seed 123, seed 2024, dan bobot ablasi. [PR #4](https://github.com/sam01149/Deeplearning_rice_disease_prediction/pull/4) · [Folder EfficientNetB0](https://drive.google.com/drive/folders/1_ewSLzhfgZnafdui2AR8KV93E8R8KBzj?usp=drive_link) |

**Kontrak inferensi.** Kedua model menerima RGB `float32` berukuran 224 × 224 dengan skala piksel 0–255. Normalisasi berjalan di dalam model. `src/data/data_utils.py` sudah menyediakan `load_for_inference()` untuk membaca orientasi EXIF, mengubah gambar ke RGB, dan menyiapkan input. Kedua model menghasilkan enam skor softmax dengan urutan yang sama, yaitu Bacterial Leaf Blight, Brown Spot, Healthy Rice Leaf, Leaf Blast, Leaf scald, dan Sheath Blight.

**Uji lokal.** Kedua bobot utama berhasil dimuat dengan TensorFlow 2.21.0 dan Keras 3.15.1, serta menghasilkan enam skor yang valid pada enam foto validasi, satu per kelas. Streamlit 1.52.2 juga berhasil diimpor. Label teratas dari jalur unggah dan jalur pembacaan dataset sama pada keenam contoh untuk setiap model. Perbedaan decoder JPEG menggeser skor hingga 3,29 poin persentase pada CNN dan 3,69 pada EfficientNetB0. Saat memeriksa kecocokan skor aplikasi dengan notebook, gunakan `load_for_inference()` pada kedua jalur.

**Data dan evaluasi.** `data/splits.csv` memuat 1.712 citra yang seluruhnya ada di repo, terdiri dari 1.435 latih, 140 validasi, dan 137 uji. Angka 3.829 dan pembagian 70/15/15 di brief merupakan rencana awal. Hasil yang tersedia di GitHub berasal dari validasi. Jika prototipe atau video memuat perbandingan Accuracy, Precision, Recall, atau F1, gunakan hasil split uji dari Evaluator setelah tersedia.

**Distribusi model.** Unduhan kedua bobot utama melalui Drive berhasil dan SHA-256 file cocok dengan metadata Drive. Folder CNN dan file `cnn_baseline.keras` memiliki akses editor untuk siapa saja yang memiliki tautan. Untuk distribusi, gunakan salinan hanya-baca dengan versi yang teridentifikasi. Akses unduh EfficientNetB0 sudah terbukti melalui akun Drive yang terhubung.

**Pekerjaan System Engineer yang tersisa.** Integrasi dua model ke Streamlit, pemilihan sumber saran penanganan untuk tiap kelas, uji unggahan foto dan kasus berkas bermasalah, panduan dependensi dan cara menjalankan aplikasi, serta video demo. Keputusan demo lokal atau publik masih terbuka.

### 4 Desember 2026 — Rancangan UI dan UX Streamlit

**Arah visual.** *Periksa daun padi* mengambil suasana catatan pengamatan di sawah. Foto daun padi asli menjadi pusat visual. Hijau batang padi memberi identitas pada tajuk dan tombol utama. Warna bulir matang dipakai khusus untuk pesan ketika hasil kedua model berbeda. Bahasa Indonesia yang lugas dan susunan yang mudah dibaca dari proyektor menjadi acuan untuk demo mahasiswa dan dosen.

Macquarie mendefinisikan *AI slop* sebagai konten generatif bermutu rendah. Audit desain kelas OIM3690 dan contoh Kosta Canatselis menunjukkan pola UI yang berulang seperti gradasi ungu-biru, judul promosi yang generik, tumpukan kartu seragam, dan ikon dekoratif. Rancangan ini memakai judul yang menyebut tugas pengguna, warna solid dengan fungsi yang jelas, foto yang benar-benar dianalisis, dan satu bidang perbandingan dengan garis pemisah tipis. [Macquarie Dictionary](https://www.macquariedictionary.com.au/word-of-the-year/word-of-the-year-2025/) · [Audit desain OIM3690](https://oim3690.github.io/guides/ai-slop/) · [Spot the Slop](https://world.hey.com/kostac/spot-the-slop-a-ui-designer-s-guide-to-fixing-ai-defaults-4c448c9c)

#### Font dan warna

Pakai **Source Sans 3** untuk judul, teks, dan kontrol. Judul utama 34–50 px dengan bobot 700. Teks utama 16 px dengan bobot 400. Skor sekitar 41 px dengan angka tabular dan satu desimal. Gunakan fallback Segoe UI lalu sans-serif. Untuk implementasi Streamlit, daftarkan font melalui konfigurasi tema dan simpan WOFF2 lokal agar demo tetap konsisten tanpa koneksi internet. [Adobe Source Sans 3](https://github.com/adobe-fonts/source-sans) · [Dokumentasi tema Streamlit](https://docs.streamlit.io/develop/concepts/configuration/theming-customize-fonts)

| Peran | Warna demo terang | Pemakaian |
| --- | --- | --- |
| Primer | `#204D37` | Tajuk dan tombol **Bandingkan model**, dengan teks putih. |
| Sekunder | `#E6EDE2` | Bingkai foto dan tombol **Ganti foto**. |
| Latar dan panel | `#F4F6F1` dan `#FFFFFF` | Kanvas dan dua area kerja. |
| Teks dan garis | `#1C2C21`, `#526154`, `#CDD7C9` | Teks utama, teks pendukung, serta pemisah. |
| Prediksi berbeda | `#754914` di atas `#F9EEDF` | Pesan bulir matang dengan judul yang menyebutkan keadaan. |
| Galat unggahan | `#8C342D` di atas `#FBEFEB` | Pesan validasi dekat kontrol unggahan. |

#### Layout dan perilaku

- Gunakan satu halaman tanpa langkah navigasi tambahan. Di desktop, letakkan **Foto daun** di kiri dan **Hasil perbandingan** di kanan dengan rasio sekitar 4:7. Tampilkan CNN Baseline di kiri dan EfficientNetB0 di kanan pada bidang hasil yang sama, dengan ukuran label dan skor setara. Di layar sempit, letakkan foto sebelum hasil dan susun dua model secara vertikal jika ruang terbatas.
- Mulai dengan satu kontrol unggah JPG atau PNG dan batas 10 MB. Setelah foto valid dimuat, tampilkan foto utuh dan aktifkan **Bandingkan model**. Tampilkan status proses, kosongkan hasil lama saat foto diganti, dan beri pesan yang bisa ditindaklanjuti jika foto rusak atau model belum tersedia.
- Untuk setiap model, tampilkan label penyakit atau daun sehat, skor dengan satu desimal, dan bagian **Gejala dan saran awal** yang bisa dibuka. Tampilkan sumber di dalam bagian tersebut. Saat prediksi berbeda, tampilkan pesan amber di atas hasil. Jelaskan bahwa skor berlaku untuk foto tersebut dan akurasi dihitung pada data uji.
- Sediakan indikator fokus keyboard dan target kontrol minimal 44 px. Gunakan label teks pada semua status. Pasangan teks dan latar utama pada rancangan terang mencapai kontras minimal 6,57:1. [W3C tentang kontras](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) · [W3C tentang reflow](https://www.w3.org/WAI/WCAG22/Understanding/reflow.html)

**Pratinjau.** Rancangan menampilkan foto validasi `IMG_20231014_173555.jpg` dan skor audit yang tercatat, yaitu 67,6% untuk hawar daun bakteri pada CNN dan 98,3% untuk blas daun pada EfficientNetB0. Unggahan lain dapat ditinjau sebagai foto, sementara inferensi baru akan tersedia saat aplikasi diintegrasikan. Dua contoh panduan pemeriksaan bersumber dari PhilRice dan UC IPM. [PhilRice](https://dbmp.philrice.gov.ph/CPD/BLB/BLB.html) · [UC IPM](https://ipm.ucanr.edu/agriculture/rice/rice-blast/)

Pratinjau diperiksa pada lebar 320, 544, 768, dan 1.024 px. Font termuat dari berkas tersemat. Kontrol keyboard, perpindahan hasil contoh, unggahan valid, format salah, berkas rusak, dan batas ukuran diuji di Chromium.

### 4 Desember 2026 — Persiapan implementasi

Branch `feature/system-engineering` dibuat dari `main` pada `abde93e`. Kedua bobot utama dan `class_labels.json` sudah tersedia lokal di `models/`, dengan SHA-256 bobot cocok dengan nilai audit dan enam label lengkap. Lingkungan yang diperiksa memakai Python 3.13.5, TensorFlow 2.21.0, Keras 3.15.1, Streamlit 1.52.2, Pillow 12.3.0, NumPy 2.3.5, dan pandas 2.3.3.

Modul `src/inference/rice.py` sudah memuat kedua model dan memvalidasi enam kelas serta dimensi model. Pada enam foto validasi, preprocessing dipanggil satu kali per foto. Label dan skor kedua model cocok dengan inferensi langsung. Pemeriksaan juga menolak berkas yang hilang dan urutan label yang salah.

Streamlit menampilkan unggahan, pratinjau, dan dua hasil inferensi nyata dengan font Source Sans 3 lokal. Uji awal memastikan prediksi dapat ditampilkan dan hasil lama hilang ketika foto diganti. Panduan observasi mencakup kelima penyakit dan daun sehat dengan sumber per kelas.

Uji browser mencocokkan label dan skor kedua model dengan audit untuk enam foto validasi. Tautan saran sesuai label hasil. Pada viewport ponsel 320 px, foto tampil di atas hasil tanpa gulir horizontal. Format yang ditolak, JPEG rusak, model hilang, dan file label hilang menghasilkan pesan yang sesuai.

README dan `requirements.txt` sudah tersedia. Setelah persetujuan publikasi, ketiga berkas diterbitkan di GitHub Release `model-artifacts-v1`. Unduhan tanpa autentikasi berhasil dan SHA-256 ketiga berkas cocok dengan berkas lokal. [Rilis bobot dan label](https://github.com/sam01149/Deeplearning_rice_disease_prediction/releases/tag/model-artifacts-v1)

## Checklist System Engineering

Disusun 4 Desember 2026 untuk prototipe **CNN baseline vs EfficientNetB0**. Kerjakan sesuai urutan dan centang setiap tugas setelah hasilnya diperiksa.

### 1. Audit dan persiapan

- [x] Periksa GitHub dan temukan artefak kedua model beserta sumber unduhannya.
- [x] Verifikasi bobot dan urutan enam kelas. Uji kedua model pada enam foto validasi.
- [x] Buat branch kerja dari `main`. Siapkan `cnn_baseline.keras`, `efficientnet_b0_seed42.keras`, dan `class_labels.json` di folder lokal `models/`, serta catat versi dependensi yang dipakai.

### 2. Integrasi inferensi

- [x] Buat modul di `src/inference/` untuk memuat kedua bobot dan memetakan keluaran ke enam label. Verifikasi model dan label saat dimuat.
- [x] Gunakan `load_for_inference()` agar satu foto menghasilkan input RGB `float32` 224 × 224 dengan skala 0–255 untuk kedua model. Jalankan kedua model pada input yang sama dan ambil label teratas serta skornya.

### 3. Antarmuka Streamlit

- [x] Tetapkan arah visual, font, palet, layout responsif, dan tampilan hasil dua model. Periksa rancangan dengan contoh foto dan skor audit.
- [x] Buat `app/app.py` dengan unggahan satu foto, pratinjau, dan tombol **Bandingkan Model**.
- [x] Tampilkan label CNN dan EfficientNetB0 beserta skor masing-masing secara berdampingan. Beri keterangan saat kedua model berbeda prediksi.
- [x] Siapkan saran penanganan bersumber untuk lima kelas penyakit dan panduan pemantauan untuk daun sehat. Tampilkan saran yang sesuai dengan masing-masing hasil.

### 4. Uji aplikasi

- [x] Cocokkan label dan skor Streamlit dengan inferensi langsung pada enam foto validasi dari audit, satu foto per kelas. Pakai foto dan fungsi preprocessing yang sama di kedua jalur.
- [x] Coba satu foto ponsel dan periksa tampilan di layar sempit. Uji berkas rusak, format yang tidak didukung, serta model atau label yang hilang. Pastikan pesan kesalahannya jelas.

### 5. GitHub dan panduan menjalankan

- [x] Buat `requirements.txt` berdasarkan lingkungan yang lulus uji. Perbarui `README.md` dengan langkah instalasi, tautan unduh bobot versi tetap dengan akses hanya-baca, nama berkas, lokasi `models/`, dan perintah `streamlit run app/app.py`.
- [x] Dari salinan repo baru, ikuti README sampai satu unggahan menghasilkan dua prediksi. PR System Engineering diajukan dengan ringkasan perubahan dan hasil uji. [PR #5](https://github.com/sam01149/Deeplearning_rice_disease_prediction/pull/5)

### 6. Demo dan pengumpulan

- [x] Siapkan video demo MP4 dari aplikasi lokal.
- [x] Rekam alur unggah foto, kedua prediksi, cara membaca skor, dan contoh saat hasil berbeda. Jika video mencantumkan Accuracy, Precision, Recall, atau F1, pakai hasil split uji dari Evaluator.
- [x] Periksa tautan GitHub dan video, lalu siapkan keduanya untuk pengumpulan bersama tautan aplikasi jika diminta.
- [x] Uji tautan publik Streamlit tanpa login dan jalankan satu foto validasi sampai kedua prediksi tampil.

### 4 Desember 2026 — Uji salinan repo baru dan pengajuan PR

Salinan baru dibuat dengan `git clone` branch `feature/system-engineering` ke folder sementara di luar repo, lalu README diikuti dari awal. Ketiga artefak dari Release `model-artifacts-v1` terunduh tanpa autentikasi (14.637.022 byte, 40.292.984 byte, dan 149 byte). `python -m venv` dan `pip install -r requirements.txt` selesai dengan versi yang dipatok, termasuk TensorFlow 2.21.0 dan Streamlit 1.52.2.

Perintah `streamlit run app/app.py` dari akar repo menyalakan aplikasi di `http://127.0.0.1:8502`; endpoint `/_stcore/health` membalas `ok` dalam dua detik. Satu foto validasi `IMG_20231014_173555.jpg` melewati `read_photo()` dan `predict_photo()` menghasilkan dua prediksi, yaitu CNN Baseline Bacterial Leaf Blight 67,6% dan EfficientNetB0 Leaf Blast 98,3%, sama dengan angka audit.

Unggahan lewat peramban belum diulang pada sesi ini, sehingga jalur unggah diperiksa lewat fungsi aplikasi yang sama. [PR #5](https://github.com/sam01149/Deeplearning_rice_disease_prediction/pull/5) mengajukan branch ini ke `main` dengan ringkasan perubahan dan hasil uji di atas, dan poin 5 checklist ditutup.

### 4 Desember 2026 — Panduan hasil dibuat lebih informatif

Penilaian dari sudut pandang klien (petani pengguna HP di sawah) menunjukkan bagian **Gejala dan saran awal** sebelumnya hanya memuat ciri gejala dan ajakan menemui penyuluh. Tidak ada tingkat urgensi, penyebab, maupun langkah yang bisa dilakukan hari itu, sehingga teks belum membantu keputusan.

`src/rice_guidance.py` diubah menjadi enam kelas dengan struktur baru: tingkat urgensi, ciri yang terlihat pada foto, penyebab (bakteri, jamur, atau bukan penyakit), 2–4 langkah hari ini, tanda kapan harus ke penyuluh, dan rujukan. Dosis dan bahan aktif tetap tidak dicantumkan; pengarahannya ke penyuluh atau label produk.

`app/app.py` menampilkan urgensi dan penyebab langsung di kartu, sedangkan ciri, langkah, tanda eskalasi, dan sumber berada di bagian **Gejala dan saran awal** yang bisa dibuka. `app/styles.css` mendapat gaya untuk lencana urgensi, baris penyebab, daftar langkah, dan baris sumber.

Pemeriksaan: keenam entri lolos validasi field dan `py_compile` untuk `app/app.py`, `src/rice_guidance.py`, dan `src/inference/rice.py`. Pratinjau kartu dengan CSS aplikasi diperiksa pada lebar 1280 px dan 360 px; dua kolom tetap sejajar di desktop dan menumpuk tanpa gulir horizontal di layar sempit. Penilaian ini belum diuji ke petani atau penyuluh sungguhan.

Catatan operasional: karena `app/app.py` mengimpor paket `src/`, perubahan pada `src/*.py` tidak terbaca oleh proses Streamlit yang sedang berjalan meskipun skrip utama ikut dimuat ulang. Jalankan ulang `streamlit run app/app.py` setelah mengubah berkas di `src/`. Gejalanya terlihat sebagai `AttributeError` pada field `Guidance` yang baru.

Istilah "penyuluh" pada teks aplikasi dan README diganti "petugas pertanian" agar lebih umum dan mencakup PPL, mantri tani, maupun petugas dinas. Entri logbook sebelumnya dibiarkan apa adanya sebagai riwayat.

### 4 Desember 2026 — Lencana urgensi dibuat sadar-keyakinan

Bentuk kartu disusun lebih dulu sebagai pratinjau HTML dengan CSS aplikasi, menampilkan tiga keadaan: versi lama, model berbeda, dan model sepakat dengan skor tinggi. Keputusan setelah membaca sebagai pengguna:

- Lencana urgensi kelas hanya tampil bila kedua model sepakat dan skor terendah ≥ 80% (`CONFIDENT_SCORE` di `app/app.py`). Selain itu lencana menjadi "Perlu dipastikan dulu" berwarna netral. Alasannya: "Perlu ditangani 1–2 hari ini" pada dua prediksi yang bertentangan mendorong petani menyemprot terlalu cepat, padahal pesan di atasnya justru meminta memastikan dulu.
- Pesan amber menyebut sumber keraguan, misalnya "skor CNN Baseline masih 65,3%", lalu "Pastikan terlebih dahulu: cocokkan ciri di bawah dengan daun Anda sebelum bertindak." Bila model sepakat tetapi skor rendah, judulnya "Keyakinan model rendah".
- Ciri gejala (`sign`) naik ke luar dropdown sebagai baris "Cocokkan dengan daun Anda", agar bisa dipakai memutuskan sebelum membuka detail.
- Eskalasi menyebut tujuan yang bisa didatangi: "Temui pihak terkait (petugas pertanian, kader, atau ketua kelompok tani) jika:", ditambah "Bawa 2–3 daun bergejala di dalam kantong plastik."
- Baris keselamatan "Saat menyemprot: pakai masker dan sarung tangan, ikuti petunjuk label, jangan mencampur obat sendiri." muncul pada kelas berpenyebab jamur.
- Istilah "kurang hara" menjadi "kurang pupuk" dan "leher malai" menjadi "tangkai malai".

Baris keselamatan "Saat menyemprot: …" dihapus pada hari yang sama setelah ditinjau ulang: pada Hawar pelepah baris itu muncul padahal saran kelasnya tidak menyebut penyemprotan sama sekali, sehingga terasa menempel tanpa alasan. Keselamatan penyemprotan dibiarkan dibahas lewat label produk dan pihak terkait.

### 4 Desember 2026 — Format demo

Pengumpulan disiapkan sebagai video MP4 dari aplikasi Streamlit lokal beserta tautan PR dan rilis model. Brief dan berkas tugas yang tersedia belum menyebut kewajiban deployment aplikasi. Persetujuan publik sebelumnya berlaku untuk rilis tiga berkas model.

Video `Demo Periksa Daun Padi.mp4` disimpan di folder workspace. Rekaman aplikasi berdurasi 2 menit 24,6 detik, resolusi 1280 × 900, dan memakai narasi bahasa Indonesia. Video menunjukkan unggahan kedua foto, prediksi berbeda, panduan bersumber, serta contoh saat model sepakat. Kedua jalur dijalankan pada aplikasi yang aktif. Rekaman menyebut skor per foto. Pemeriksaan visual dan dekode H.264 serta AAC lulus.

Verifikasi pengumpulan diulang dari clone baru branch publik `main` pada `d0f676e`. Ketiga artefak diunduh tanpa autentikasi dan cocok dengan SHA-256 rilis. Pemasangan dalam venv baru lulus `pip check`. Perintah README menyalakan Streamlit, unggahan sungguhan melalui Chromium menampilkan skor 67,6% dan 98,3%, dan kedua kartu menampilkan lencana **Perlu dipastikan dulu**. PR #5 dan #6 sudah tergabung ke `main`. [Repo](https://github.com/sam01149/Deeplearning_rice_disease_prediction) · [PR #5](https://github.com/sam01149/Deeplearning_rice_disease_prediction/pull/5) · [PR #6](https://github.com/sam01149/Deeplearning_rice_disease_prediction/pull/6) · [Rilis artefak](https://github.com/sam01149/Deeplearning_rice_disease_prediction/releases/tag/model-artifacts-v1)

### 4 Desember 2026 — Persiapan Streamlit Community Cloud

Branch `deploy/streamlit-cloud` memakai `app/cloud.py` sebagai entrypoint dengan Python 3.13. Aplikasi mengambil ketiga artefak dari rilis publik `model-artifacts-v1` ketika inferensi pertama diminta. Setiap unduhan diverifikasi ukuran dan SHA-256 sebelum masuk cache sementara. Jalur lokal tetap memakai `app/app.py` dan berkas pada `models/`.

Uji persiapan membuka entrypoint, menolak hash yang tidak cocok, mengunduh artefak ke cache kosong, dan memastikan cache dipakai ulang. Foto validasi yang sama menghasilkan skor yang diharapkan, yaitu CNN 67,6% dan EfficientNetB0 98,3%.

### 4 Desember 2026 — Perbaikan dependensi Streamlit Cloud

Deployment menggunakan Python 3.14.10. Instalasi awal berhenti karena TensorFlow 2.21.0 tidak menyediakan wheel CPython 3.14. `requirements.txt` kini memilih TensorFlow 2.22.0 pada Python 3.14 dan mempertahankan TensorFlow 2.21.0 pada Python 3.13. Resolusi dependensi Python 3.14 untuk Linux x86_64 berhasil memilih TensorFlow 2.22.0.

Uji instalasi pada Python 3.14 juga menemukan impor yang ambigu di `app/cloud.py`. Entrypoint sekarang memuat `app.app` sebagai paket, dan `AppTest` berhasil membuka aplikasi dari lingkungan yang baru.

Streamlit mengambil perbaikan setelah aplikasi di-reboot. Log Cloud mengonfirmasi instalasi TensorFlow 2.22.0 selesai. Aplikasi publik terbuka tanpa login. Unggahan `IMG_20231014_173555.jpg` menghasilkan CNN **Hawar daun bakteri (67,6%)**, EfficientNetB0 **Blas daun (98,3%)**, dan pesan **Prediksi berbeda**. [Aplikasi publik](https://deeplearningricediseaseprediction.streamlit.app/)

### 4 Desember 2026 — Rujukan panduan lapangan dan kamera HP

Label tetap seperti **Perlu ditangani 1–2 hari ini** berasal dari teks antarmuka. Model memprediksi kelas dari satu foto. Rujukan UC IPM untuk blas mempertimbangkan perkembangan gejala, fase pertumbuhan, dan kondisi lapangan. Sesuai masukan pengguna, label tambahan di bawah skor dihapus. Pengamatan dan tanda untuk berkonsultasi dengan petugas pertanian ada di **Gejala dan saran awal**. Pesan perbedaan prediksi atau keyakinan rendah tampil sekali di atas perbandingan. [Panduan blas UC IPM](https://ipm.ucanr.edu/agriculture/rice/rice-blast/)

Rujukan bercak cokelat dan hawar pelepah diganti setelah satu tautan lama kehabisan waktu dan satu mengembalikan HTTP 403. Tautan hawar daun bakteri diarahkan ke halaman RRDI yang judulnya menyebut penyakit. Enam tautan yang dipakai berhasil merespons HTTP 200.

Panel **Foto daun** kini menyediakan **Unggah foto** dan **Ambil foto**. Opsi kamera aktif setelah dipilih. Keduanya memeriksa format gambar dan membandingkan CNN Baseline serta EfficientNetB0 melalui alur inferensi yang sama. Hasil dikosongkan saat sumber atau foto berubah.

### 7 Desember 2026 — Navigasi dan ringkasan performa pada prototipe

Aplikasi Streamlit menampilkan navigasi atas **Periksa daun** dan **Performa model**. Tab pemeriksaan terbuka pertama kali. Panel unggah, tombol perbandingan, dan tampilan hasil dirapikan untuk desktop dan ponsel. Tab performa merangkum akurasi, precision makro, recall makro, dan F1 makro pada 137 foto uji. Rerata dan simpangan baku dari tiga seed ditampilkan dengan dua desimal, sesuai catatan evaluasi dan pembulatan di Tabel 4 laporan. Inferensi foto memakai checkpoint seed 42.

Kedua entrypoint lulus pemeriksaan Streamlit 1.52.2. Uji browser lokal mencakup navigasi keyboard, tampilan pada lebar 320, 390, 768, dan 1.440 px, serta pengunggahan foto validasi yang menghasilkan skor 67,6% dan 98,3%. Foto dan prediksi tetap tersedia setelah berpindah tab. Perubahan diterapkan di repo lokal.

### 7 Desember 2026 — Penjelasan hasil uji untuk pembaca dashboard

Tab **Performa model** mendahulukan arti hasil bagi pembaca. Ringkasan menguraikan keunggulan EfficientNetB0 dalam akurasi keseluruhan dan CNN Baseline dalam F1 makro. Panduan memakai contoh blas daun untuk menerangkan precision dan recall, menjelaskan bobot yang sama untuk tiap kelas pada metrik makro, dan memberi contoh cara membaca simpangan baku. Catatan di bawahnya menunjukkan bahwa kedua model yang dipakai tab **Periksa daun** sama-sama menjawab benar pada 90 dari 137 foto uji untuk seed 42.

### 7 Desember 2026 — Ringkasan disusun untuk pembaca awam

Ringkasan tab **Performa model** memakai padanan sekitar 66 dan 64 prediksi benar per 100 foto untuk menjelaskan rata-rata akurasi. Hasil untuk model yang tersedia di aplikasi, yaitu 90 dari 137 foto yang benar untuk masing-masing model pada seed 42, diletakkan sebelum tabel. Istilah teknis tetap dapat ditemukan pada label metrik dan dijelaskan dengan pertanyaan praktis. Arti tanda ± diterangkan sebagai variasi hasil tiga percobaan dengan angka pada tabel sebagai contoh.
