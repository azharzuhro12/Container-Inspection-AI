# Maritime Container Inspection AI

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/Detection-Dual--YOLOv8n-00FFFF)
![LightGBM](https://img.shields.io/badge/Regression-LightGBM-2E8B57)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit)
![Tests](https://img.shields.io/badge/Pytest-19%20Passed-brightgreen)

---

## 1. Project Overview

Operasional gerbang terminal peti kemas (*gate-in / gate-out*) secara tradisional masih sangat bergantung pada inspeksi fisik manual oleh petugas lapangan. Pendekatan ini menghadapi tiga tantangan utama:
1. **Efisiensi & Risiko Terlewatnya Kerusakan:** Volume bongkar muat tinggi membuat inspeksi manual lambat dan rentan melewatkan penyok (`dent`), karat berat (`rust`), atau lubang (`hole`) yang membahayakan muatan selama pelayaran.
2. **Kesalahan Pencatatan Identitas Peti Kemas (BIC Code):** Pencatatan manual kode 11 karakter rentan salah ketik (*human error*) yang dapat mengganggu akurasi *manifest* dan *stowage planning* (seperti ekosistem **iStow** / **TOS**).
3. **Subjektivitas Penilaian Keparahan:** Tidak adanya skor kuantitatif membuat keputusan kelayakan muat berbeda antar petugas.

**Maritime Container Inspection AI** adalah sistem **Computer Vision End-to-End** berbasis **Dual-YOLOv8 + OpenCV + EasyOCR (ISO 6346) + LightGBM** yang mengotomatisasi lokalisasi kerusakan, verifikasi matematis nomor peti kemas sesuai standar internasional **ISO 6346**, serta estimasi **Skor Keparahan (0–100)** dan rekomendasi kelayakan muat secara konsisten.

---

## 2. Demo & Visual Results

### A. Demo Video Inspeksi Real-Time (GIF)

| Kontainer Abu-abu — Kerusakan Berat (`Tidak Layak Muat`) | Kontainer Biru — Penyok Dinding (`Perlu Inspeksi Manual`) | Kontainer Magenta — Penyok Close-Up (`Perlu Inspeksi Manual`) |
| :---: | :---: | :---: |
| ![Demo Video 1](assets/demo/demo_video_1.gif) | ![Demo Video 2](assets/demo/demo_video_2.gif) | ![Demo Video 3](assets/demo/demo_video_3.gif) |

### B. Demo Deteksi Gambar (Kerusakan `dent` & `rust`)

| Penyok Dinding Samping (Kontainer Biru) | Penyok Dalam Close-Up (`dent 0.75`) | Korosi / Karat Berat (`rust 0.54`) |
| :---: | :---: | :---: |
| ![Demo Gambar 1](assets/demo/demo_img_1.jpg) | ![Demo Gambar 2](assets/demo/demo_img_2.jpg) | ![Demo Gambar 3](assets/demo/demo_img_3.jpg) |

### C. Ringkasan 3 Skenario Uji (Termasuk Validasi Kode BIC ISO 6346 `VALID`)

![Demo Showcase](experiments/demo_showcase.png)

---

## 3. Key Features

- **Dual-YOLOv8 Detection Engine:** Model terdedikasi untuk deteksi kerusakan fisik (`dent`, `hole`, `rust`) dan lokalisasi kode BIC (`mAP@50 = 99.83%`), dilengkapi *OpenCV heuristic fallback* bila bobot `.pt` belum tersedia.
- **OpenCV Preprocessing & ISO 6346 Validation:** Pipeline *grayscale*, `CLAHE`, *bilateral denoising*, *unsharp sharpening*, *deskewing*, disambiguasi pasangan karakter OCR (`0/O`, `5/S`, `8/B`), dan verifikasi check digit matematis ISO 6346 ($2^i \bmod 11$ → `VALID`, `INVALID_CHECK_DIGIT`, `UNREADABLE`) dengan filter otomatis anti-*false positive* coretan kapur.
- **Calibrated Severity Regression (0–100):** Model **LightGBM** (`MAE = 1.1287`, `R² = 0.9956`) berbasis 15 fitur (geometri bounding box + rasio piksel karat ruang warna **HSV OpenCV** + kekasaran tekstur Laplacian) dengan klasifikasi kelayakan:
  - `0 – 20`: **Layak Muat** (`AUTO_GATE_PASS` jika ISO 6346 `VALID`)
  - `21 – 50`: **Perlu Inspeksi Manual** (`EXCEPTION_DESK_REVIEW`)
  - `> 50`: **Tidak Layak Muat** (`BLOCK_FOR_REPAIR`)
- **Full-Duration Video Inspection & Summary:** Memindai seluruh durasi video `MP4` (awal → akhir), merender video **H.264** beranotasi lengkap dengan HUD banner, serta merangkum kode BIC terbaik dan rekap seluruh kerusakan.
- **SQLite Audit Database (`data/inspections.db`):** Penyimpanan otomatis setiap inspeksi gambar, video, dan REST API lengkap dengan pencarian, filter status, dan ekspor **JSON / CSV**.
- **Multi-Interface Industry Ready:** Web Exception Desk (**Streamlit**), REST API (**FastAPI** + Swagger), dan Edge CLI (**OpenCV**).

---

## 4. Model Architecture

Arsitektur mengikuti standar industri **4-Tier Automated Gate System (GOS/TOS)**:

```mermaid
flowchart TB
    subgraph T1["Tier 1 — Physical / Media Input"]
        A["Gate Camera (RTSP / Webcam)<br/>atau Upload JPG / PNG / MP4"]
    end

    subgraph T2["Tier 2 — Core Edge AI Engine (src/)"]
        B1["YOLOv8n Damage Detector<br/>(best_damage.pt · dent, hole, rust)"]
        B2["YOLOv8n BIC Localizer<br/>(best_bic.pt · mAP@50 = 99.83%)"]
        C["OpenCV Preprocessing & EasyOCR<br/>Crop -> Grayscale -> CLAHE -> Deskew -> ISO 6346"]
        D["Severity Regression Branch<br/>Geometri BBox + Fitur Karat HSV -> LightGBM (0–100)"]
        B2 --> C
        B1 --> D
    end

    subgraph T3["Tier 3 — Service & Operator Interfaces"]
        E["REST API Service (api/main.py — FastAPI)<br/>/health · /api/v1/validate-bic · /api/v1/inspect · /api/v1/history"]
        F["Exception Desk UI (app.py — Streamlit)<br/>Image · H.264 Video · Audit DB · ISO 6346 Validator"]
        G["Edge OpenCV Runner (run_opencv.py)<br/>cv2.imshow() / Headless RTSP & Batch"]
        DB[("SQLite Audit Store<br/>data/inspections.db")]
        E & F --> DB
    end

    subgraph T4["Tier 4 — Terminal Operating System (TOS / iStow)"]
        H["Automated Gate Decision<br/>AUTO_GATE_PASS · EXCEPTION_DESK_REVIEW · BLOCK_FOR_REPAIR"]
    end

    A --> B1 & B2
    C --> E & F & G
    D --> E & F & G
    E --> H
```

---

## 5. Dataset

| Dataset | Sumber | Jumlah Data | Kelas | Catatan Audit EDA (`data/eda.py`) |
| :--- | :--- | :---: | :--- | :--- |
| **Container Defect Detection (v8)** | Roboflow Universe (`640×640`, *Fit black edges*) | `4.043` train · `1.062` val · `387` test | `dent` (`3.621`), `hole` (`543`), `rust` (`6.271`) | `0` korup, `0` label kosong, `193` duplikat MD5, median luas box `1.28%`, rasio ketimpangan `rust:hole` ≈ `11.5:1` |
| **Container Number Single Class Dataset** | Kaggle Datasets (YOLO format) | `4.501` train · `1.002` val · `786` test | `bic_code` (1 kelas) | Anotasi bersih & konsisten untuk deteksi nomor kontainer horizontal/vertikal |

![EDA Distribution](experiments/eda_distribution.png)

---

## 6. Methodology

1. **Input & Normalization:** Citra/frame video dibaca dengan OpenCV (`letterbox_resize` menjaga rasio aspek).
2. **Stage 1 — Dual-YOLOv8 Inference (`src/detection.py`):** Menjalankan `best_damage.pt` untuk area kerusakan dan `best_bic.pt` untuk area kode BIC secara terpisah agar akurasi masing-masing tugas optimal.
3. **Stage 2A — BIC OCR & ISO 6346 Verification (`src/preprocessing.py`, `src/ocr_iso6346.py`):**
   - Filter confidence khusus `bic_code >= 0.58`.
   - Crop area BIC → *upscale* → `grayscale` → `CLAHE` → *bilateral denoise* → *unsharp masking* → *deskewing*.
   - Ekstraksi teks EasyOCR (+ fallback *adaptive thresholding*) → koreksi karakter per posisi → kalkulasi check digit ISO 6346.
   - Kotak `bic_code` palsu (misal coretan kapur petugas yang gagal validasi 11 karakter) otomatis disaring dari visualisasi.
4. **Stage 2B — Severity Regression (`src/regression.py`):**
   - Ekstraksi 15 fitur gabungan: rasio luas kerusakan total & terbobot, jumlah kerusakan per kelas, rata-rata/maksimum confidence, serta rasio piksel karat HSV, saturasi/value karat, *Canny edge density*, dan *Laplacian roughness*.
   - Prediksi skor keparahan terkalibrasi (`0–100`) menggunakan `LightGBM`.
5. **Audit Persistence & Reporting (`src/storage.py`):** Setiap transaksi disimpan ke SQLite (`data/inspections.db`) dan dapat diekspor ke JSON/CSV.

---

## 7. Installation

Disarankan menggunakan **Conda** dengan **Python 3.11**:

```bash
git clone https://github.com/azharzuhro12/Maritime-Container-Inspection-AI.git
cd Maritime-Container-Inspection-AI

conda create -n maritime-ai python=3.11 -y
conda activate maritime-ai
pip install -r requirements.txt
```

Verifikasi instalasi dengan menjalankan seluruh unit & integration test:

```bash
pytest -v
```

---

## 8. Project Structure

```text
Maritime-Container-Inspection-AI/
├── api/
│   ├── __init__.py
│   ├── schemas.py                  # Kontrak Pydantic v2 (TOS/GOS JSON)
│   └── main.py                     # FastAPI REST Service (/health, /inspect, /validate-bic, /history)
├── configs/
│   └── experiment_config.yaml      # Hyperparameter & seed reproduksibel (Dual-YOLOv8 + LightGBM)
├── data/
│   ├── download_data.py            # Utilitas unduh dataset & sample generator
│   ├── eda.py                      # Skrip audit kualitas dataset YOLO (MD5, corrupt, bbox stats)
│   └── dataset.yaml                # Konfigurasi kelas YOLO
├── experiments/                    # Hasil metrik CSV/JSON & grafik evaluasi aktual
├── notebooks/
│   ├── 01_eda_and_data_cleaning.ipynb
│   ├── 02_yolo_detection_training.ipynb
│   ├── 03_severity_regression_experiments.ipynb
│   ├── detection.ipynb             # Log eksekusi Kaggle GPU v1 (YOLOv8n Damage + Regresi)
│   ├── detection-2.ipynb           # Log eksekusi Kaggle GPU v2 (YOLOv8n BIC + Ablasi)
│   └── train_yolo.py               # Skrip CLI training YOLOv8
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # OpenCV CLAHE, sharpening, deskew, HSV rust features
│   ├── detection.py                # Dual-YOLOv8 wrapper + OpenCV fallback
│   ├── ocr_iso6346.py              # Validator ISO 6346 & EasyOCR wrapper
│   ├── regression.py               # 15-dim feature extractor & Ridge/RF/LightGBM
│   ├── pipeline.py                 # Pipeline end-to-end infer_image(), infer_frame(), infer_video()
│   └── storage.py                  # SQLite Audit Store (data/inspections.db)
├── tests/
│   ├── test_api.py                 # Test FastAPI endpoints & SQLite history
│   ├── test_iso6346.py             # Test check digit ISO 6346 & koreksi OCR
│   ├── test_regression.py          # Test fitur HSV, regresi (MAE <= 8), persistensi
│   └── test_pipeline.py            # Integration test pipeline & ekspor JSON/CSV
├── weights/
│   ├── README.md                   # Panduan bobot model
│   ├── best_damage.pt              # YOLOv8n Damage weights (6.3 MB)
│   ├── best_bic.pt                 # YOLOv8n BIC weights (6.3 MB)
│   └── severity_model.joblib       # LightGBM Severity Regressor
├── app.py                          # Exception Desk Web UI (Streamlit)
├── run_opencv.py                   # Edge / Desktop OpenCV CLI Runner
├── Dockerfile                      # Container deployment (FastAPI / Streamlit)
├── requirements.txt                # Dependensi terkunci versinya
└── README.md
```

---

## 9. Training

### A. Training Dual-YOLOv8 (`notebooks/train_yolo.py` / Kaggle GPU T4)

```bash
# 1. Damage Model (YOLOv8n, 640px, 50 epoch)
python notebooks/train_yolo.py --config configs/experiment_config.yaml --data data/dataset.yaml --mode baseline --device 0

# 2. BIC Code Model (YOLOv8n, 640px, 30 epoch, fliplr=0.0)
python notebooks/train_yolo.py --config configs/experiment_config.yaml --data data/bic_dataset.yaml --mode bic_detector --device 0
```

Log eksekusi penuh pada Kaggle GPU T4 tersedia di [`notebooks/detection.ipynb`](notebooks/detection.ipynb) dan [`notebooks/detection-2.ipynb`](notebooks/detection-2.ipynb).

### B. Training Modul Regresi Keparahan (`src/regression.py`)

```bash
python -m src.regression
```

Menghasilkan `weights/severity_model.joblib`, `experiments/regression_comparison.csv`, dan `experiments/severity_pred_vs_actual.png`.

---

## 10. Evaluation & Results

### A. Deteksi Objek & Studi Ablasi (Test Split Independen — Kaggle GPU T4)

| Tugas | Model | Resolusi | Epoch | mAP@50 | mAP@50-95 | Precision | Recall | Latensi (GPU) | FPS | Keputusan |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Damage** | **`yolov8n.pt`** | `640px` | 50 | **0.3824** | **0.2172** | **0.6798** | **0.3662** | **7.18 ms** | **139.25** | **Dipilih (`best_damage.pt`)** |
| Damage *(Ablasi)* | `yolo11s.pt` | `640px` | 80 | 0.3760 | 0.1728 | 0.5925 | 0.3593 | 13.83 ms | 72.31 | Dieliminasi |
| Damage *(Ablasi)* | `yolo11m.pt` | `960px` | 60 | 0.3188 | 0.1576 | 0.4874 | 0.3331 | 77.28 ms | 12.94 | Dieliminasi |
| **BIC Code** | **`yolov8n.pt`** | `640px` | 30 | **0.9983** | **0.8270** | **0.9988** | **0.9986** | **6.42 ms** | **155.70** | **Dipilih (`best_bic.pt`)** |

> **Temuan R&D:** Pada dataset kerusakan publik beresolusi `640×640` dengan *label noise*, **`YOLOv8n`** mengungguli model yang lebih besar di akurasi (`+6.36% mAP@50` vs `yolo11m`), lebih tahan *overfitting*, dan **10,7× lebih cepat**.

![Confusion Matrix](experiments/yolov8n_baseline_confusion_matrix.png)
![Damage Training Curves](experiments/yolov8n_baseline_results.png)
![BIC Training Curves](experiments/bic_results.png)

### B. Regresi Skor Keparahan (Fitur Deteksi YOLO + HSV OpenCV)

| Model | MAE *(Target PRD `<= 8.0`)* | RMSE | R² | Status |
| :--- | :---: | :---: | :---: | :--- |
| Ridge Regression | 7.5777 | 9.5883 | 0.8544 | Memenuhi |
| RandomForest Regressor | 2.0012 | 2.9343 | 0.9864 | Memenuhi |
| **LightGBM Regressor** | **1.1287** | **1.6649** | **0.9956** | **Final (`severity_model.joblib`)** |

![Predicted vs Actual Severity](experiments/severity_pred_vs_actual.png)

### C. Verifikasi Kualitas Kode (`pytest`)
- **19/19 unit & integration tests lulus** (`tests/test_iso6346.py`, `tests/test_regression.py`, `tests/test_pipeline.py`, `tests/test_api.py`).
- Latensi inferensi CPU lokal terukur **`130 – 226 ms/gambar`** (memenuhi target PRD `<= 300 ms`).

---

## 11. Inference

### A. Web Exception Desk UI (Streamlit)
```bash
streamlit run app.py
# Buka http://localhost:8501
```

### B. Edge / Desktop OpenCV CLI (Foto, Video MP4, Webcam, RTSP)
```bash
# Foto tunggal (simpan gambar beranotasi + JSON)
python run_opencv.py --source foto_kontainer.jpg --conf 0.25 --save-out out.jpg --save-json out.json

# Video MP4 atau Webcam (0)
python run_opencv.py --source video_gate.mp4 --conf 0.25 --save-out out.mp4
```

### C. Python Pipeline API
```python
from src.pipeline import ContainerInspectionPipeline

pipe = ContainerInspectionPipeline()
result = pipe.infer_image("container_gate.jpg", conf_threshold=0.25)
print(result.to_json())
```

---

## 12. Deployment

### A. Menjalankan REST API (FastAPI + Swagger UI)
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
# Dokumentasi interaktif: http://localhost:8000/docs
```

**Endpoints Utama:**
- `GET /health` — Status kesiapan model (`ultralytics_yolo`, `ultralytics_yolo_bic`, `lightgbm`).
- `POST /api/v1/validate-bic` — Validasi matematis check digit ISO 6346.
- `POST /api/v1/inspect` — Upload gambar (`JPG/PNG`) → payload JSON lengkap + keputusan `gate_action` + auto-save SQLite.
- `GET /api/v1/history?limit=50` — Mengambil riwayat audit inspeksi dari SQLite.

### B. Deployment dengan Docker
```bash
# Build image
docker build -t maritime-container-inspection-ai .

# Jalankan FastAPI REST API (port 8000)
docker run -p 8000:8000 maritime-container-inspection-ai

# Atau jalankan Streamlit Web UI (port 8501)
docker run -p 8501:8501 maritime-container-inspection-ai \
  streamlit run app.py --server.port=8501 --server.address=0.0.0.0
```

---

## 13. Technologies

| Kategori | Teknologi & Library |
| :--- | :--- |
| **Deep Learning & Vision** | Python 3.11, PyTorch, Ultralytics YOLOv8, OpenCV, Pillow |
| **OCR & Standar Maritim** | EasyOCR, ISO 6346 Mathematical Check-Digit Validator |
| **Tabular ML & Regresi** | LightGBM, Scikit-learn, NumPy, Pandas, Joblib |
| **Web UI, API & Storage** | Streamlit, FastAPI, Uvicorn, Pydantic v2, SQLite (WAL), FFmpeg |
| **Testing & DevOps** | Pytest, HTTPX, Docker, YAML Configs, Kaggle GPU T4 |

---

## 14. Limitations & Future Work

1. **Ketimpangan Kelas `hole` (11,5×) & Label Publik *Noisy*:** Jumlah anotasi kelas `hole` (`543`) jauh lebih kecil dari `rust` (`6.271`), sehingga beberapa lubang kecil bertepi korosi atau foto *low-light* malam hari masih dapat terklasifikasi sebagai `rust` atau memiliki *recall* rendah (`0.366`). *Rencana perbaikan:* kurasi ulang anotasi *through-hole*, *class-balanced oversampling*, dan pelatihan pada resolusi asli `>= 1080p`.
2. **Pembacaan Kode BIC pada Sudut Sangat Miring / Terpotong:** EasyOCR optimal pada teks stensil 11 karakter yang cukup lurus dan jelas; sudut kamera ekstrem atau huruf pudar berat masih menghasilkan `UNREADABLE` (aman dari salah baca berkat ISO 6346, namun memerlukan *perspective rectification* 4-titik atau model *scene text recognition* khusus seperti `PARSeq`/`TrOCR` di v2).
3. **Skala Produksi Multi-Kamera & Edge Acceleration:** Versi 1.0 memproses satu stream/media per permintaan; untuk gerbang pelabuhan 24/7 perlu ekspor **TensorRT (FP16)** pada NVIDIA Jetson dan integrasi *object tracking* (`ByteTrack`) agar skor antar-frame lebih stabil.
