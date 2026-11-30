# Model Weights Directory (Final Dual-YOLOv8 + LightGBM)

Folder ini menyimpan bobot model terlatih untuk arsitektur final **Dual-YOLOv8 + LightGBM**:

| File | Arsitektur | Metrik Test Aktual | Cara Mendapatkan |
| :--- | :--- | :--- | :--- |
| `best_damage.pt` | `YOLOv8n` (`640px`, 50 epoch) | `mAP@50 = 0.3824`, `Precision = 0.6798`, `139.25 FPS` | Sudah tersedia (hasil training Kaggle `notebooks/detection.ipynb`) |
| `best_bic.pt` | `YOLOv8n` (`640px`, 30 epoch) | `mAP@50 = 0.9983`, `Precision = 0.9988`, `155.70 FPS` | Ekstrak `best_bic.pt` dari `maritime_ai_v2_outputs.zip` (`notebooks/detection-2.ipynb`) ke folder ini |
| `severity_model.joblib` | `LightGBM Regressor` | `MAE = 1.1287`, `RMSE = 1.6649`, `R² = 0.9956` | Sudah tersedia (atau latih ulang via `python -m src.regression`) |

> **Catatan:** Jika `best_bic.pt` belum diletakkan di folder ini, pipeline tetap berjalan normal untuk deteksi kerusakan dan regresi keparahan. Begitu `best_bic.pt` disalin ke `weights/best_bic.pt`, deteksi kode BIC + OCR ISO 6346 otomatis aktif di `app.py`, `api/main.py`, dan `run_opencv.py`.
