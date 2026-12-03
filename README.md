# FaceRecogAbsensi — Evaluasi Biometrik Komparatif (OpenCV)

Sistem presensi/pengenalan wajah dua-tahap untuk penelitian akademis (Sinta 4), membandingkan **Eigenfaces**, **Fisherfaces**, dan **LBPH** berbasis `opencv-contrib-python`.

> **Etika & Kebijakan Data Biometrik**  
> Seluruh data wajah dikumpulkan dengan *informed consent* tertulis responden. Data hanya disimpan secara lokal untuk penelitian akademis, tidak dikirim ke pihak ketiga, dan dapat dihapus atas permintaan responden.

## Arsitektur

**Two-Stage Pipeline**
1. **Deteksi**: Haar Cascade (`haarcascade_frontalface_default.xml`)
2. **Pengenalan**: Eigenfaces / Fisherfaces / LBPH (`cv2.face`)

**Struktur proyek**
```text
.
├── dataset/
│   ├── train/<integer_id>/      # 80% sampel per subjek (interleaved)
│   ├── test/<integer_id>/       # 20% sampel per subjek (hold-out)
│   └── impostor/<label>/        # subjek tidak terdaftar (tidak masuk students.csv)
├── models/                      # trainer_eigen.yml, trainer_fisher.yml, trainer_lbph.yml
├── logs/
│   ├── students.csv             # mapping Integer_ID, NIM, Nama, Tanggal_Daftar
│   ├── attendance_log.csv
│   ├── experiment_results.csv
│   ├── best_thresholds.csv      # output evaluator -> input realtime
│   ├── threshold_sweep_*.csv
│   ├── per_identity_*.csv
│   └── detection_report.csv
├── figures/                     # far_frr_eigen.png, far_frr_fisher.png, far_frr_lbph.png
├── config.py
├── utils.py
├── preprocessing.py
├── detector.py
├── capture_dataset.py
├── train_models.py
├── evaluator.py
├── realtime_app.py
└── requirements.txt
```

## Pencegahan Error / Keputusan Teknis

- **`cv2.face` dependency**: dipin ke `opencv-contrib-python>=4.10.0.84,<5.0`; dicek runtime via `utils.check_cv2_face()`.
- **NumPy/Python**: mendukung wheel biner modern (NumPy 2.x). Disarankan **Python 3.10–3.12**; **Python 3.14** juga didukung (diverifikasi pada environment ini).
- **ID mapping**: `cv2.face` hanya menerima label `np.int32`. `students.csv` memetakan `Integer_ID` ↔ NIM/Nama; lookup pakai nilai kolom, **bukan** `iloc` posisional.
- **Dimensi ketat**: semua wajah diproses ke **100×100, uint8, grayscale (CV_8UC1)** melalui `preprocessing.preprocess_face()` — dipakai di capture/train/eval/realtime.
- **Hold-out split**: capture menyimpan 50 sampel per subjek dengan split **interleaved 80/20** (setiap indeks ke-5 → test) untuk mengurangi leakage temporal frame berurutan.
- **Impostor terpisah**: `--impostor` menyimpan ke `dataset/impostor/` tanpa entry di `students.csv`.
- **FisherFace guard**: butuh ≥2 kelas dan ≥2 sampel/kelas; kalau belum cukup, training FisherFace di-skip dengan pesan jelas.
- **Threshold sync**: `evaluator.py` menulis `logs/best_thresholds.csv` (EER + FAR≤1% operasional). `realtime_app.py` membacanya saat startup; `config.py` sebagai fallback.
- **Definisi metrik**: 
  - Genuine diterima benar: `distance <= thr` dan ID prediksi = ID asli.
  - **FRR event**: genuine ditolak (*Unknown*) **atau** salah dikenali sebagai ID lain.
  - **FAR event**: impostor diterima sebagai ID terdaftar mana pun.
  - `GAR = 100 − FRR`. EER = titik FAR≈FRR (interpolasi linear saat crossing).

## Instalasi

```bash
# Disarankan Python 3.10-3.12; Python 3.14 juga didukung (wheel biner)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# Verifikasi cepat
python -c "import cv2, numpy, pandas, sklearn; print(cv2.__version__, numpy.__version__); print('cv2.face=', hasattr(cv2,'face'))"
```

## Urutan Eksekusi

### 1) Daftarkan subjek terdaftar (minimal 2 subjek untuk FisherFace)
```bash
python capture_dataset.py --name "Andi" --nim "220101001"
python capture_dataset.py --name "Budi" --nim "220101002"
```
- 50 sampel/subjek: 40 ke `dataset/train/<id>/`, 10 ke `dataset/test/<id>/` (interleaved).
- Metadata tersimpan ke `logs/students.csv`.

### 2) Capture impostor (tidak terdaftar)
```bash
python capture_dataset.py --impostor --label "orang_luar_1"
python capture_dataset.py --impostor --label "orang_luar_2"
```

### 3) Latih model
```bash
python train_models.py
```
Output: `models/trainer_eigen.yml`, `trainer_fisher.yml`, `trainer_lbph.yml`.

### 4) Evaluasi + Threshold Tuning
```bash
python evaluator.py
```
Output:
- `logs/best_thresholds.csv` (Threshold_EER, EER, Threshold_FAR1, FAR/FRR/ACC)
- `logs/threshold_sweep_<algo>.csv`, `logs/per_identity_<algo>.csv`
- `logs/detection_report.csv`
- `figures/far_frr_eigen.png`, `far_frr_fisher.png`, `far_frr_lbph.png`

### 5) Aplikasi real-time
```bash
python realtime_app.py
# dengan log eksperimen terkontrol:
python realtime_app.py --distance_cm 60 --lighting normal --yaw 0 --log-experiment
```
Kontrol: `e` Eigen, `f` Fisher, `l` LBPH, `q` keluar.

Output:
- `logs/attendance_log.csv` (ID, Nama, Tanggal, Jam, Algoritma, Distance) — cooldown 3 detik/ID.
- `logs/experiment_results.csv` (jika `--log-experiment`).

## Skema CSV

- **students.csv**: `Integer_ID,NIM,Nama,Tanggal_Daftar`
- **attendance_log.csv**: `ID,Nama,Tanggal,Jam,Algoritma,Distance`
- **experiment_results.csv**: `Waktu,Jarak_cm,Pencahayaan,Sudut_Yaw,Algoritma,Status_Prediksi,Distance,FPS,ProcessingTime_ms,DetectionTime_ms,RecognitionTime_ms`
- **best_thresholds.csv**: `Algoritma,Threshold_EER,EER,Threshold_FAR1,FAR_at_FAR1,FRR_at_FAR1,ACC_at_EER`

## Catatan Reproducibility

- `RANDOM_SEED = 42` di `config.py` (untuk prosedur yang memerlukan randomness).
- Split interleaved deterministik (bukan random shuffle) agar dataset hold-out stabil.
- LBPH parameter dieksplisitkan: `radius=1, neighbors=8, grid_x=8, grid_y=8`.
- Threshold grid dan parameter Haar tercatat di `config.py`.

## Troubleshooting

- **`cv2.face` tidak ditemukan**: uninstall `opencv-python`, install `opencv-contrib-python` sesuai `requirements.txt`.
- **FisherFace di-skip**: daftarkan minimal 2 subjek dengan sampel train cukup.
- **Webcam tidak terbuka**: coba `--camera 1` atau cek permission OS.
- **NumPy ABI error**: pastikan `numpy<2.0` dan Python 3.9–3.11.
- **Semua prediksi Unknown**: jalankan `evaluator.py` lalu pastikan `logs/best_thresholds.csv` terbentuk; cek apakah threshold terlalu ketat untuk kondisi pencahayaan.
