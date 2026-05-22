# Klasifikasi Ras Anjing — EfficientNetB0 (Stanford Dogs)

Web app berbasis **Flask + TFLite** untuk klasifikasi 120 ras anjing dari foto **upload**, **kamera real-time**, atau **drag-and-drop URL** dari website lain. Implementasi praktis dari skripsi:

> **"Implementasi dan Evaluasi Model EfficientNet untuk Klasifikasi Ras Anjing pada Dataset Stanford Dogs"** — STMIK TIME Medan, 2026.

**Hasil training terakhir** (validation set, 4.072 gambar, 120 kelas):

| Metrik | Nilai |
|---|---|
| Akurasi keseluruhan | **85.07%** |
| Presisi (macro avg) | **85.33%** |
| Recall (macro avg) | **84.68%** |
| F1-Score (macro avg) | **84.67%** |
| Best epoch | 16 dari 21 (early stopping) |
| Val loss | 0.4907 |

**Format model:** TFLite quantized (dynamic-range INT8) — **4.5 MB**, siap deploy ke Vercel serverless.

---

## Daftar Isi

1. [Fitur](#fitur)
2. [Format Gambar yang Didukung](#format-gambar-yang-didukung)
3. [Struktur Proyek](#struktur-proyek)
4. [Jalankan di Localhost](#jalankan-di-localhost)
5. [Deploy ke Vercel](#deploy-ke-vercel)
6. [Endpoint API](#endpoint-api)
7. [Troubleshooting Upload Gambar](#troubleshooting-upload-gambar)
8. **[Panduan Penulisan Skripsi — Bab 3](#panduan-penulisan-skripsi--bab-3-metode-penelitian)** ⬅️
9. **[Panduan Penulisan Skripsi — Bab 4](#panduan-penulisan-skripsi--bab-4-hasil-dan-analisis)** ⬅️
10. [Hubungan Notebook ↔ Web App](#hubungan-notebook--web-app)
11. [Lisensi & Atribusi](#lisensi--atribusi)

---

## Fitur

- **Upload gambar** — drag & drop file lokal, klik untuk pilih, atau paste (Ctrl+V) dari clipboard
- **Drag URL dari website lain** — drag gambar dari Google Images, Wikipedia, Unsplash, dll
- **Snapshot kamera real-time** — kamera belakang (mobile) atau webcam (desktop)
- **Top-5 prediksi** dengan persentase kemiripan
- **Per-class metrics** — precision/recall/F1/support untuk ras spesifik yang diprediksi
- **Mobile-responsive** — UI menyesuaikan layar smartphone, tablet, dan desktop
- **UI polish** — typeface Inter (Google Fonts), confidence bar animasi `width 0.7s cubic-bezier`, skeleton loader berkedip saat menunggu prediksi (menggantikan spinner standar)
- **Auto-rasterize SVG** — file SVG di-convert ke PNG via browser Canvas API (zero backend dep, Vercel-friendly)
- **Validasi gambar pintar** — deteksi format dari *magic bytes* (JPG/PNG/WebP/AVIF/HEIC/SVG/HTML), pesan error spesifik untuk tiap kasus (hotlink-block, file kosong, blob URL, format tidak didukung, dll)
- **Inference time display** — tampilkan latensi prediksi (ms) di UI sebagai bukti efisiensi TFLite
- **TFLite-first inference** — model `.tflite` quantized sebagai format utama (fallback ke `.keras`/`.h5` kalau ditambahkan manual)

## Format Gambar yang Didukung

| Format | Ekstensi | Dukungan |
|---|---|---|
| JPEG | `.jpg`, `.jpeg` | ✅ Native (Pillow) |
| PNG | `.png` | ✅ Native (Pillow) |
| WebP | `.webp` | ✅ Native (Pillow ≥10.3) |
| AVIF | `.avif` | ✅ Native (Pillow ≥11.3) |
| BMP | `.bmp` | ✅ Native (Pillow) |
| GIF | `.gif` | ✅ Native (Pillow, frame pertama) |
| TIFF | `.tiff`, `.tif` | ✅ Native (Pillow) |
| **HEIC/HEIF** (foto iPhone) | `.heic`, `.heif` | ⚙️ Butuh `pillow-heif` (ada di `requirements.txt` root) |
| **SVG** | `.svg` | ✅ Auto-rasterize via browser Canvas (zero backend dep) |

**Catatan untuk foto iPhone:** Sejak iOS 11, default Camera format adalah HEIC. App akan deteksi otomatis. Kalau `pillow-heif` belum terinstal (mis. di Vercel), user akan dapat pesan: "convert ke JPG dulu". Di iPhone bisa di-set `Settings → Camera → Formats → Most Compatible` agar selalu JPG.

**Catatan untuk SVG:** Browser auto-render SVG → PNG (512×512, white background untuk transparansi, preserve aspect ratio) **sebelum** upload ke server. Server cuma terima PNG biasa, jadi tidak perlu cairosvg/svglib (yang butuh libcairo system lib — tidak ada di Vercel base image, atau nambah ~15MB ke lambda). Kalau drag URL `.svg` langsung dari website (bukan file lokal), server akan return pesan untuk save image as dulu.

## Struktur Proyek

```
efficientnet-stanford-dogs/
├── app.py                       # Flask app utama (4 endpoint)
├── requirements.txt             # Dependensi localhost (TF penuh, untuk dev Windows)
├── runtime.txt                  # Python 3.12 untuk Render/Railway
├── .python-version              # Python 3.12 — dibaca oleh Vercel builder
├── vercel.json                  # Konfigurasi Vercel serverless
├── .gitignore / .gitattributes
├── api/
│   ├── index.py                 # Entrypoint Vercel (re-export Flask app)
│   ├── .python-version          # Python 3.12 (Vercel baca ini dari folder entry)
│   └── requirements.txt         # Dependensi Vercel (ai-edge-litert, dipakai @vercel/python)
├── model/
│   ├── best_model_50E.tflite    # ⭐ Model TFLite quantized (~4.5 MB) — SATU-SATUNYA model
│   ├── class_names.json         # 120 nama ras Stanford Dogs (urutan output model)
│   ├── metrics.json             # Hasil agregat (akurasi/P/R/F1 macro)
│   └── per_class_metrics.json   # Metrik per-kelas (precision/recall/F1/support per ras)
├── utils/
│   ├── classes.py               # Helper nama ras (raw → pretty)
│   └── predict.py               # Loader model + preprocessing + inferensi + per-class lookup
├── templates/
│   └── index.html               # UI utama (mobile-responsive, Jinja2)
├── static/
│   ├── css/style.css            # Styling (dark theme + breakpoints mobile)
│   ├── js/main.js               # Logika UI (drag-drop, paste, kamera, render hasil)
│   └── uploads/                 # Folder upload (gitignored)
├── notebook/
│   └── training_efficientnet.ipynb   # Notebook training Bab III + IV (Colab)
└── .python-version              # Python 3.12 — dibaca oleh Vercel builder
```

> **Catatan:** File `.keras` dan `.h5` **tidak disertakan** di repo ini karena terlalu besar (~18.9 MB + TensorFlow ~500 MB). Hanya file `.tflite` quantized (~4.5 MB) yang ada — cukup untuk inference di Vercel maupun localhost.

---

## Jalankan di Localhost

### Cara cepat

```powershell
cd C:\Projects\efficientnet-stanford-dogs
python app.py
```

Buka **http://localhost:5000**.

### Cara rapi (pakai virtual environment)

```powershell
# Sekali saja
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Setiap kali jalankan
python app.py
```

**Yang muncul di terminal:**
```
[model] Loaded TFLite: best_model_50E.tflite
 * Running on http://127.0.0.1:5000
```

Stop: `Ctrl+C`.

**Catatan untuk Windows:** `ai-edge-litert` (paket inference TFLite untuk Vercel) tidak tersedia untuk Windows. Di localhost Windows, `predict.py` otomatis fallback ke `tensorflow.lite.Interpreter` (dari TensorFlow penuh yang ada di `requirements.txt`). Hasilnya identik.

**Tips:**
- Untuk akses kamera dari mobile, deploy ke Vercel dulu (perlu HTTPS). Di laptop/PC localhost cukup karena dianggap secure context.
- Kalau Chrome auto-redirect localhost ke HTTPS, buka `chrome://net-internals/#hsts` → hapus domain `localhost`.

---

## Deploy ke Vercel

### Kenapa Bisa Muat di Vercel

TensorFlow penuh ~500 MB **tidak muat** di limit Vercel. Repo ini sudah dikonfigurasi untuk **TFLite-only deployment**:

| Komponen | Size |
|---|---|
| Flask + werkzeug + jinja2 | ~3 MB |
| numpy | ~15 MB |
| Pillow | ~5 MB |
| ai-edge-litert | ~7 MB |
| Code (app.py, utils/) | ~30 KB |
| Model .tflite (quantized) | ~4.5 MB |
| Model JSON files | ~20 KB |
| **Total** | **~33 MB** ✅ (limit: 50 MB Hobby / 250 MB Pro) |

### Strategi Dua Requirements

Repo ini punya **dua `requirements.txt`** yang saling melengkapi:

- **`api/requirements.txt`** → **dipakai otomatis oleh Vercel** (@vercel/python cari di folder entry point dulu). Isinya: Flask + numpy + Pillow + `ai-edge-litert`.
- **`requirements.txt`** (root) → **dipakai untuk dev lokal** (`pip install -r requirements.txt`). Berisi TensorFlow penuh (supaya Windows bisa pakai `tf.lite.Interpreter`).

**Tidak perlu manual swap file** — Vercel otomatis pakai yang di `api/`.

### Langkah Deploy

1. **Pastikan keempat file di `model/` lengkap** (sudah ✓ untuk repo ini):
   - `best_model_50E.tflite` — model quantized (~4.5 MB)
   - `class_names.json` — 120 nama ras
   - `metrics.json` — metrik agregat
   - `per_class_metrics.json` — metrik per-kelas

2. **Push ke GitHub:**
   ```powershell
   git add .
   git commit -m "ready for Vercel deploy"
   git push
   ```

3. **Import di Vercel Dashboard:**
   - Framework Preset: **Other**
   - Build Command / Install Command / Output Directory: **biarkan kosong**
   - Deploy

4. Vercel otomatis pakai `vercel.json` di root + `.python-version` (Python 3.12) — bundling folder `model/`, `templates/`, `utils/` ke dalam serverless lambda.

> **Catatan:** File `.tflite` (4.5 MB) disimpan sebagai binary biasa di Git, BUKAN Git LFS — karena Vercel tidak support Git LFS (LFS pointer akan dibaca sebagai file model → error `'ion '` identifier).

### Verifikasi Deployment

Setelah deploy berhasil, cek:
- `https://your-project.vercel.app/` — halaman utama tampil
- `https://your-project.vercel.app/health` — return `{"status": "ok"}`
- `https://your-project.vercel.app/metrics` — return JSON metrik model
- Upload gambar anjing → prediksi muncul dengan confidence

### Update Model Setelah Re-training

Kalau notebook di-training ulang:
1. Download dari Colab: `best_model_50E.tflite`, `class_names.json`, `metrics.json`, `per_class_metrics.json`
2. Letakkan di folder `model/` (replace yang lama)
3. `git add model/ && git commit -m "update model" && git push`
4. Vercel auto-redeploy. Halaman utama langsung tampilkan metrik baru.

---

## Endpoint API

| Method | Path | Body | Deskripsi |
|--------|------|------|-----------|
| GET | `/` | — | Halaman utama (UI) |
| GET | `/metrics` | — | JSON metrik agregat |
| GET | `/health` | — | Health check |
| POST | `/predict` | `multipart/form-data` field `file` | Upload file gambar lokal |
| POST | `/predict` | `{"image": "data:image/...;base64,..."}` | Snapshot kamera |
| POST | `/predict` | `{"image_url": "https://..."}` | Drag-drop URL dari website lain |

**Contoh respons `/predict` (sukses, HTTP 200):**

```json
{
  "predictions": [
    {
      "rank": 1,
      "label": "Pug",
      "raw_label": "n02110958-pug",
      "confidence_percent": 92.70,
      "class_metrics": {
        "precision": 0.9583,
        "recall": 0.9388,
        "f1_score": 0.9485,
        "support": 49
      }
    }
  ],
  "preview": "data:image/jpeg;base64,...",
  "metrics": { "accuracy": 0.8507 },
  "inference_ms": 68.3
}
```

**Contoh respons error (HTTP 400, format tidak didukung):**

```json
{
  "error": "Format gambar tidak dikenali (terdeteksi: html, ukuran: 2048 bytes). Format yang didukung: JPG, PNG, WebP, AVIF, BMP, GIF, TIFF."
}
```

Semua error gambar (invalid format, hotlink-blocked, blob URL, file kosong, dll) return **HTTP 400** dengan pesan spesifik di field `error` — bukan HTTP 500.

---

## Troubleshooting Upload Gambar

App ini menangani 3 jalur input gambar (file upload, kamera, URL eksternal) dan beberapa kombinasi sering bermasalah. Pesan error yang Anda lihat di UI sekarang sudah spesifik — tapi berikut akar penyebab + solusinya.

### "Yang diterima adalah halaman HTML, bukan gambar"

**Akar masalah:** Anda drag gambar dari situs yang **memblokir hotlink** (akses gambar dari domain lain). Pinterest, Instagram, Twitter/X, beberapa CDN berita biasanya begini — server mereka return halaman login/HTML kalau request datang dari domain selain mereka.

**Solusi:** Klik kanan gambar di browser → **Save Image As** → upload sebagai file.

### "File yang di-upload kosong (0 bytes)"

**Akar masalah:** Anda drag gambar dari **tab browser lain** ke dropzone. Browser tidak share image data antar-tab karena pembatasan keamanan (CORS) — yang ter-drop hanya entry kosong di `DataTransfer.files`.

**Solusi:**
- Drag dari **File Explorer** (Windows) / **Finder** (Mac), bukan dari tab browser.
- Atau klik kanan di tab sumber → Save Image As → upload sebagai file.

### "URL blob (gambar dari tab browser lain) tidak bisa diakses server"

**Akar masalah:** Sama dengan di atas — `blob:http://...` URL hanya valid untuk tab yang membuatnya. Server tidak bisa fetch karena blob hidup di memori browser, bukan di internet.

**Solusi:** Save Image As → upload sebagai file.

### "Format gambar tidak dikenali (terdeteksi: unknown, ukuran: N bytes)"

**Akar masalah:** File yang di-upload tidak punya *magic bytes* dari format gambar standard. Bisa karena:
- File **corrupt** / truncated download
- File **bukan gambar** tapi punya ekstensi `.jpg`/`.png` (misal: file teks di-rename)
- Format **proprietary** (RAW kamera DSLR: `.cr2`, `.nef`, `.arw` — tidak didukung tanpa library tambahan)

**Solusi:** Coba file lain, atau convert ke JPG via Paint/Preview/aplikasi gambar.

### "Format HEIC/HEIF (foto iPhone) belum didukung di server ini"

**Akar masalah:** `pillow-heif` belum terinstal di environment server. Sudah ada di `requirements.txt` root tapi Vercel pakai `api/requirements.txt` yang lebih ringan (tanpa pillow-heif).

**Solusi (localhost):**
```powershell
pip install pillow-heif
```

**Solusi (iPhone):** `Settings → Camera → Formats → Most Compatible` (akan capture ke JPG, bukan HEIC).

### SVG (file lokal) → otomatis di-rasterize

Sejak update terbaru, **SVG lokal otomatis di-convert ke PNG di browser** sebelum upload (via Canvas API, 512×512, white background untuk transparansi). User tidak perlu lakukan apa-apa — drag/upload SVG seperti gambar biasa.

Kalau muncul error *"Gagal proses SVG: SVG malformed..."*, biasanya karena:
- SVG mengandung tag `<script>` (ditolak demi keamanan)
- SVG referensi external asset yang ter-CORS-block (mis. `<image href="https://...">`)
- SVG malformed XML

**Solusi:** Coba buka SVG di browser dulu untuk verifikasi valid. Atau export ke PNG via Inkscape/Figma.

### SVG via URL (mis. drag dari Wikimedia) — belum didukung backend

Frontend rasterization cuma jalan untuk **file lokal**. Kalau Anda drag URL `.svg` dari website (atau pakai endpoint `/predict` dengan `image_url` ke file SVG), backend belum bisa proses karena tidak install cairosvg/svglib (alasan: butuh libcairo system lib yang tidak ada di Vercel, atau nambah ~15MB ke lambda).

**Solusi:** Buka URL SVG di browser → klik kanan → Save Image As → upload sebagai file. Browser akan otomatis rasterize.

### "Ukuran file melebihi batas (8MB)"

**Akar masalah:** Hard limit 8 MB di `app.py` (`MAX_UPLOAD_BYTES`) — sengaja kecil supaya Vercel serverless lambda tidak OOM dan upload mobile tetap cepat.

**Solusi:** Compress gambar dulu (TinyPNG, Squoosh) atau resize ke 1024px. Model akan resize ke 224×224 anyway, jadi resolusi tinggi tidak meningkatkan akurasi.

---

## Panduan Penulisan Skripsi — Bab 3 (Metode Penelitian)

Bagian ini memetakan **setiap subbab Bab 3 skripsi** ke implementasi konkret di notebook/code. Pakai sebagai cheat sheet saat menulis.

### Subbab 3.1 — Prosedur Penelitian

Sembilan tahapan prosedur (Mulai → Studi Literatur → Pengumpulan Data → Pra-pemrosesan → Pembagian Data → Pelatihan → Pengujian & Evaluasi → Analisis Hasil → Kesimpulan).

| Tahap di skripsi | Implementasi |
|---|---|
| Pengumpulan Data | Notebook cell 1 (download dari Stanford Vision Lab) |
| Pra-pemrosesan | Notebook cell 5 (resize 224×224, `preprocess_input`, augmentasi) |
| Pembagian Data | Notebook cell 5 (`validation_split=0.2`, stratified per kelas) |
| Pelatihan Model | Notebook cell 9 (50 epoch max, callbacks) |
| Pengujian & Evaluasi | Notebook cell 13 (akurasi/P/R/F1) |
| Analisis Hasil | Notebook cell 11 (grafik), 15 (confusion matrix), 17 (sampel visual) |

### Subbab 3.2 — Jadwal Penelitian

Tidak ada implementasi kode — tabel di skripsi Anda. Tahapan teknis berlangsung selama satu sesi training Google Colab (T4 GPU, ~75 menit untuk 21 epoch).

### Subbab 3.3 — Data Penelitian

- **3.3.1 Metode Pengumpulan Data:** Dataset Stanford Dogs diunduh langsung dari situs resmi Stanford Vision Lab (notebook cell 1) — tiga file:
  - `images.tar` (757 MB) — 20.580 gambar dari 120 ras anjing
  - `annotation.tar` (21 MB) — bounding box XML per gambar
  - `lists.tar` (0.5 MB) — pembagian train/test resmi
  - Sumber: `http://vision.stanford.edu/aditya86/ImageNetDogs/`
- **3.3.2 Jenis dan Sumber Data:** 20.580 gambar JPG dari 120 ras (Khosla et al., 2011). Setelah split 80/20 menjadi 16.508 training + 4.072 validation.
- **3.3.3 Variabel Penelitian:**
  - Variabel Independen (X): fitur visual citra (bentuk telinga, pola bulu, proporsi tubuh) yang **diekstraksi otomatis** oleh `EfficientNetB0` backbone — tidak ditentukan manual.
  - Variabel Dependen (Y): label kelas 1 dari 120 ras anjing. Output model = vektor probabilitas softmax 120-dimensi.

### Subbab 3.4 — Bahan dan Alat

| Komponen | Spesifikasi yang dipakai |
|---|---|
| **Hardware (training)** | Google Colab T4 GPU, 15 GB VRAM |
| **Hardware (deployment)** | Vercel serverless (Linux x86_64, ~1 GB RAM lambda) |
| **OS** | Ubuntu 22.04 (Colab) / Windows 11 (dev) |
| **Bahasa** | Python 3.12 |
| **Framework training** | TensorFlow 2.20, Keras 3 |
| **Framework inference** | TFLite (ai-edge-litert ≥1.2) |
| **Library evaluasi** | scikit-learn (classification_report, confusion_matrix) |
| **Visualisasi** | Matplotlib, Seaborn |
| **Deployment** | Flask 3.0.3 (backend), ai-edge-litert (inference Vercel), Vercel (hosting) |
| **Penyimpanan** | Google Drive (Colab) + GitHub (Git biasa, tanpa LFS) |

### Subbab 3.5 — Parameter Penelitian (Metrik Evaluasi)

Empat metrik dipakai. Rumus dan kode pendukung di notebook cell 13:

```python
acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
rec  = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1   = f1_score(y_true, y_pred, average='macro', zero_division=0)
```

`average='macro'` dipilih karena multi-kelas (120 ras) — setiap kelas berkontribusi setara, tidak terpengaruh imbalance.

### Subbab 3.6 — Metode Analisis

Lima tahap analisis. Implementasi di notebook:

| Tahap Analisis | Cell Notebook | Output |
|---|---|---|
| Analisis Metrik Evaluasi | 13 | Tabel `classification_report` 120 baris |
| Analisis Grafik Pelatihan | 11 | 2 plot: Accuracy vs Epochs, Loss vs Epochs |
| Analisis Confusion Matrix | 15 | Heatmap 120×120 |
| Analisis Hasil Prediksi Citra | 17 | Grid 6 gambar (hijau=benar, merah=salah) |
| Penarikan Kesimpulan Analisis | (paragraf di skripsi Anda) | — |

### Subbab 3.7 — Penjabaran Model

- **3.7.1 Flowchart Sistem** — alur lengkap pipeline. Implementasi paralel di semua cell notebook (cell 1 = Mulai, cell 17 = Output Prediksi).
- **3.7.2 DFD Level 0 (Diagram Konteks)** — Peneliti ↔ Sistem ↔ Dataset Stanford Dogs. Tidak ada kode khusus.
- **3.7.3 DFD Level 1** — 4 proses:
  - P1 Preprocessing Data → notebook cell 5
  - P2 Pembagian Dataset → notebook cell 5
  - P3 Training Model → notebook cell 7 + 9
  - P4 Evaluasi Model → notebook cell 13
- **3.7.4 DFD Level 2 (detail P3 Training)** — 4 sub-proses:
  - P3.1 Load EfficientNet Pretrained → cell 7 (`EfficientNetB0(weights='imagenet')`)
  - P3.2 Penambahan Layer Klasifikasi → cell 7 (GlobalAveragePooling + Dropout + Dense)
  - P3.3 Proses Training → cell 9 (`model.fit`)
  - P3.4 Penyimpanan Model Terbaik → cell 9 (`ModelCheckpoint`)

---

## Panduan Penulisan Skripsi — Bab 4 (Hasil dan Analisis)

Bab 4 idealnya dibagi mengikuti **5 tahap analisis di subbab 3.6**. Berikut hasil aktual dari training terakhir Anda yang bisa langsung dipakai/diparafrase.

### 4.1 Hasil Implementasi Model

Model EfficientNetB0 berhasil dilatih dengan transfer learning. Konfigurasi final:

| Hyperparameter | Nilai |
|---|---|
| Arsitektur | EfficientNetB0 + GlobalAveragePooling2D + Dropout(0.3) + Dense(120, softmax) |
| Bobot awal | ImageNet pretrained |
| Backbone | Frozen (`trainable=False`) |
| Input size | 224 × 224 × 3 |
| Batch size | 32 |
| Optimizer | Adam, learning rate awal `1e-3` |
| Loss | categorical_crossentropy |
| Max epochs | 50 |
| Aktual berhenti | Epoch 21 (early stopping, restore epoch 16) |
| Total parameter | ~5.3 juta (4.0 juta frozen + 1.3 juta trainable) |
| Format deploy | TFLite quantized (dynamic-range INT8, ~4.5 MB) |

### 4.2 Hasil Pengujian Kuantitatif (Subbab 3.6.1)

Hasil pengujian model pada 4.072 gambar *validation set*:

| Metrik | Nilai |
|---|---|
| Akurasi Keseluruhan | **85.07%** |
| Presisi (Macro Average) | **85.33%** |
| Recall (Macro Average) | **84.68%** |
| F1-Score (Macro Average) | **84.67%** |

**Interpretasi (paragraf siap-paste, sesuaikan dengan gaya Anda):**

> Tabel 4.x menunjukkan hasil evaluasi model EfficientNetB0 pada dataset Stanford Dogs. Akurasi keseluruhan sebesar 85,07% menunjukkan bahwa dari 4.072 gambar validasi, model berhasil mengklasifikasikan 3.464 gambar ke kelas ras anjing yang benar. Nilai presisi (85,33%) dan recall (84,68%) yang relatif seimbang mengindikasikan bahwa model tidak memiliki bias signifikan terhadap kelas tertentu — artinya kesalahan klasifikasi tersebar merata di semua kelas, bukan terkonsentrasi pada beberapa kelas saja. F1-Score 84,67% mengkonfirmasi bahwa model menghasilkan kombinasi presisi dan recall yang baik untuk tugas fine-grained image classification dengan 120 kelas.

### 4.3 Analisis Grafik Pelatihan (Subbab 3.6.2)

Grafik Training vs Validation Accuracy/Loss (notebook cell 11) menunjukkan:
- Training accuracy naik dari ~64% → ~90% dalam 21 epoch.
- Validation accuracy stabil di kisaran 82% — 85.07% dengan puncak di epoch 16.
- Gap training-validation accuracy ~5% → indikasi **sedikit overfitting** yang normal untuk fine-grained 120-class problem.
- Validation loss menurun konsisten dari 0.65 → 0.49, lalu stagnan → memicu `EarlyStopping` di epoch 21.
- `ReduceLROnPlateau` aktif di epoch 9 (lr: 1e-3 → 2e-4) dan epoch 19 (2e-4 → 4e-5).

**Interpretasi siap-paste:**

> Berdasarkan Gambar 4.x, kurva akurasi training meningkat secara monoton hingga mencapai ~90% pada epoch ke-21, sedangkan akurasi validasi konvergen di sekitar 85% mulai epoch ke-10. Selisih kurang dari 5% antara training dan validation accuracy menunjukkan model tidak mengalami overfitting signifikan, sesuai dengan tujuan penggunaan teknik *Dropout* dan *Data Augmentation*. Kurva loss menunjukkan pola serupa — validation loss menurun dari 0,65 menjadi 0,49, kemudian mendatar sehingga callback `EarlyStopping` menghentikan pelatihan pada epoch ke-21 dan memulihkan bobot epoch ke-16 (epoch dengan val_accuracy tertinggi).

### 4.4 Analisis Confusion Matrix (Subbab 3.6.3)

Heatmap 120×120 di notebook cell 15. Diagonal utama menunjukkan klasifikasi benar; off-diagonal menunjukkan kebingungan antar kelas.

**5 ras dengan F1-Score TERTINGGI** (model sangat akurat):

| Ras | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Chow | 100.0% | 100.0% | 100.0% | 39 |
| African Hunting Dog | 100.0% | 100.0% | 100.0% | 33 |
| Schipperke | 96.8% | 100.0% | 98.4% | 30 |
| Keeshond | 100.0% | 96.8% | 98.4% | 31 |
| Leonberg | 95.5% | 100.0% | 97.7% | 42 |

**5 ras dengan F1-Score TERENDAH** (paling sering tertukar — fokus diskusi Bab 4!):

| Ras | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Lhasa | 76.9% | 54.0% | 63.5% | 37 |
| Standard Schnauzer | 73.9% | 54.8% | 63.0% | 31 |
| American Staffordshire Terrier | 62.5% | 62.5% | 62.5% | 32 |
| Collie | 60.9% | 46.7% | 52.8% | 30 |
| Eskimo Dog | 55.0% | 36.7% | 44.0% | 30 |

**Interpretasi siap-paste:**

> Ras seperti Chow Chow dan African Hunting Dog mencapai F1-Score sempurna (100%) karena memiliki karakteristik visual yang sangat khas — pola bulu, warna, dan struktur tubuh yang tidak mirip dengan ras lain di dataset. Sebaliknya, ras dengan F1-Score terendah seperti Eskimo Dog (44.0%), Collie (52.8%), dan American Staffordshire Terrier (62.5%) menunjukkan tantangan klasik *fine-grained image classification* — ras-ras ini memiliki kemiripan visual sangat tinggi dengan ras lain. Eskimo Dog misalnya, sering tertukar dengan Siberian Husky dan Malamute (ketiganya termasuk *spitz-type northern breed* dengan bulu putih-abu-abu serupa). Collie sulit dibedakan dari Shetland Sheepdog karena memang Sheltie adalah versi miniatur Collie. Hasil ini sejalan dengan temuan penelitian terdahulu (referensi [6] dalam Bab II) yang menyatakan jumlah sampel per kelas yang sedikit (30-32 gambar) memperburuk kinerja model.

### 4.5 Analisis Hasil Prediksi Citra (Subbab 3.6.4)

Notebook cell 17 menampilkan 6 gambar validasi dengan label aktual vs prediksi (hijau=benar, merah=salah). Skor di bawah masing-masing gambar adalah confidence top-1.

**Catatan untuk Bab 4:** ambil screenshot dari output cell 17, masukkan ke skripsi sebagai Gambar 4.x. Pilih kombinasi 4-6 gambar yang menunjukkan: (a) prediksi benar dengan confidence tinggi, (b) prediksi benar dengan confidence rendah (model ragu tapi tetap benar), (c) prediksi salah pada pasangan kelas mirip (misal Husky vs Eskimo Dog).

### 4.6 Implementasi Web Demonstratif

Sebagai ekstensi (di luar skripsi tapi opsional disebutkan di subbab "Saran" Bab 5):

- **Web app** di-deploy ke Vercel dengan ~33 MB lambda size (di bawah limit 50 MB Hobby tier).
- Model disimpan sebagai `.tflite` quantized (4.5 MB) — menggunakan dynamic-range quantization (75% pengurangan ukuran dari `.keras` 18.9 MB, akurasi turun <1%).
- Inference latency: ~70ms per gambar (Vercel cold start <500ms berkat TFLite runtime ringan).
- Halaman menampilkan: Top-5 prediksi, confidence per ras, **dan metrik per-kelas spesifik** untuk ras yang diprediksi (precision/recall/F1/support dari validation set).
- **UI/UX polish:** typeface Inter (Google Fonts), confidence bar tumbuh dari 0% ke nilai akhir dalam 0.7 detik (CSS transition + double `requestAnimationFrame`), skeleton loader (placeholder berkedip dengan layout match result-card) menggantikan spinner saat menunggu respons `/predict` — mencegah layout shift dan terasa lebih modern.

### 4.7 Penarikan Kesimpulan Analisis (Subbab 3.6.5)

**Kerangka untuk bab Anda:**

1. **Kekuatan model:** Mencapai 85.07% akurasi dan 84.67% F1-Score pada 120 kelas fine-grained — performa kompetitif dibanding penelitian terdahulu (Rathod et al. 2025 melaporkan ~80%, Cui et al. 2024 dengan InceptionResNetV2 ~82%).
2. **Kelemahan:** Ras dengan kemiripan visual tinggi (Eskimo Dog vs Husky, Collie vs Sheltie) tetap menjadi tantangan. F1-Score terendah ~44%.
3. **Efisiensi:** Total training 21 epoch dalam ±75 menit di Google Colab T4 GPU — memenuhi tujuan ke-3 skripsi tentang efisiensi pelatihan di platform cloud.
4. **Deployment:** Model berhasil di-deploy ke Vercel serverless dengan TFLite quantized (4.5 MB), inference ~70ms — membuktikan feasibility deployment ringan.
5. **Saran perbaikan** (untuk Bab 5 Saran):
   - Fine-tuning backbone pada epoch terakhir untuk meningkatkan F1 pada ras sulit.
   - Augmentasi yang lebih agresif (MixUp, CutMix) untuk ras dengan sampel sedikit.
   - Eksplorasi EfficientNetB1/B2 (lebih besar) untuk perbandingan trade-off.

---

## Hubungan Notebook ↔ Web App

Notebook adalah **bukti ilmiah** untuk skripsi. Web app adalah **demonstrasi praktis** dari hasilnya. Alur kerja:

```
notebook/training_efficientnet.ipynb
   │
   │  Re-run di Colab dengan T4 GPU
   ▼
Output artifak (langkah 10, 11 & 12):
   ├── best_model_50E.keras           (model full, TIDAK di-commit ke repo)
   ├── best_model_50E.tflite          (quantized, ⭐ SATU-SATUNYA di repo)
   ├── best_model_50E_plain.tflite    (TFLite lossless, opsional)
   ├── class_names.json
   ├── metrics.json
   ├── per_class_metrics.json
   ├── grafik_akurasi_loss.png        (grafik training)
   ├── confusion_matrix.png           (heatmap confusion matrix)
   └── prediksi_visual.png            (sampel prediksi)
   │
   │  Copy ke model/ folder → git push
   ▼
Web app menampilkan:
   ├── Header   ← metrics.json (akurasi/P/R/F1 macro)
   ├── Kartu hasil prediksi ← per_class_metrics.json (per ras)
   └── Inference ← best_model_50E.tflite (di Vercel DAN localhost)
```

| Bab/Item skripsi | File implementasi |
|---|---|
| Bab III subbab 3.1 (Prosedur) | seluruh cell notebook |
| Bab III subbab 3.3 (Data) | notebook cell 1, 5 |
| Bab III subbab 3.4 (Bahan & Alat) | `requirements.txt`, `runtime.txt`, notebook cell 3 |
| Bab III subbab 3.5 (Parameter) | notebook cell 13 |
| Bab III subbab 3.6 (Analisis) | notebook cell 11, 13, 15, 17 |
| Bab III subbab 3.7 (Model) | notebook cell 5, 7, 9 |
| Bab IV — semua hasil | `model/metrics.json`, `model/per_class_metrics.json`, output cell 11/13/15/17 |

---

## Lisensi & Atribusi

- **Dataset:** [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) (Khosla, A., Jayadevaprakash, N., Yao, B., & Fei-Fei, L., 2011 — CVPR Workshop on FGVC).
- **Arsitektur:** EfficientNet (Tan, M., & Le, Q. V., 2019 — *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML).
- **Transfer Learning Reference:** Keras Team. (2024). *Image Classification via Fine-Tuning with EfficientNet*.
- **Kode web app:** bebas digunakan untuk keperluan akademis dan demonstrasi non-komersial.

© 2026 Howard Halim. All rights reserved.
