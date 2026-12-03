"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Seluruh citra wajah yang dikumpulkan dalam proyek ini hanya digunakan untuk
penelitian akademis. Pengumpulan data dilakukan dengan persetujuan tertulis
(informed consent) dari setiap responden. Data disimpan secara lokal dan tidak
dikirim ke server pihak ketiga. Responden dapat meminta penghapusan data
kapan saja dengan menghubungi peneliti.

config.py -- Konfigurasi global, path, parameter, dan threshold.
"""
from __future__ import annotations

from pathlib import Path

import cv2

# --------------------------------------------------------------------------- #
# Path dasar proyek
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent

DATASET_DIR = ROOT / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
IMPOSTOR_DIR = DATASET_DIR / "impostor"

MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
FIGURES_DIR = ROOT / "figures"

STUDENTS_CSV = LOGS_DIR / "students.csv"
ATTENDANCE_CSV = LOGS_DIR / "attendance_log.csv"
EXPERIMENT_CSV = LOGS_DIR / "experiment_results.csv"
BEST_THRESHOLDS_CSV = LOGS_DIR / "best_thresholds.csv"
THRESHOLD_SWEEP_CSV = LOGS_DIR / "threshold_sweep.csv"

HAAR_CASCADE_FILENAME = "haarcascade_frontalface_default.xml"

# --------------------------------------------------------------------------- #
# Parameter deteksi & preprocessing
# --------------------------------------------------------------------------- #
SCALE_FACTOR = 1.2
MIN_NEIGHBORS = 5
MIN_SIZE = (30, 30)

# Semua citra hasil crop WAJIB 100x100, uint8, grayscale (CV_8UC1).
FACE_SIZE = (100, 100)

RANDOM_SEED = 42
TRAIN_RATIO = 0.8
CAPTURE_SAMPLES = 50
CAPTURE_DELAY_SEC = 0.25          # jeda antar capture agar sampel tidak identik
ATTENDANCE_COOLDOWN_SEC = 3.0     # debounce presensi per ID
FPS_ALPHA = 0.1                   # smoothing FPS (EMA)
FAR_TARGET_PCT = 1.0              # ambang operasional: FAR <= 1%

# --------------------------------------------------------------------------- #
# Algorithm registry
# --------------------------------------------------------------------------- #
# threshold_grid dinyatakan dalam "distance" OpenCV (semakin kecil = semakin cocok).
ALGORITHMS = {
    "e": {
        "key": "eigen",
        "name": "Eigenfaces",
        "model_path": MODELS_DIR / "trainer_eigen.yml",
        "default_threshold": 4000.0,
        "threshold_grid": tuple(range(500, 10001, 100)),
    },
    "f": {
        "key": "fisher",
        "name": "Fisherfaces",
        "model_path": MODELS_DIR / "trainer_fisher.yml",
        "default_threshold": 3000.0,
        "threshold_grid": tuple(range(200, 8001, 100)),
    },
    "l": {
        "key": "lbph",
        "name": "LBPH",
        "model_path": MODELS_DIR / "trainer_lbph.yml",
        "default_threshold": 70.0,
        "threshold_grid": tuple(range(0, 101, 2)),
    },
}

DEFAULT_ALGORITHM = "l"

# --------------------------------------------------------------------------- #
# Header CSV (kontrak skema antar modul)
# --------------------------------------------------------------------------- #
STUDENTS_HEADER = ["Integer_ID", "NIM", "Nama", "Tanggal_Daftar"]
ATTENDANCE_HEADER = [
    "ID", "Nama", "Tanggal", "Jam", "Algoritma", "Distance",
]
EXPERIMENT_HEADER = [
    "Waktu", "Jarak_cm", "Pencahayaan", "Sudut_Yaw", "Algoritma",
    "Status_Prediksi", "Distance", "FPS", "ProcessingTime_ms",
    "DetectionTime_ms", "RecognitionTime_ms",
]
BEST_THRESHOLDS_HEADER = [
    "Algoritma", "Threshold_EER", "EER", "Threshold_FAR1",
    "FAR_at_FAR1", "FRR_at_FAR1", "ACC_at_EER",
]
THRESHOLD_SWEEP_HEADER = [
    "Algoritma", "Threshold", "FAR", "FRR", "GAR", "ACC",
]


def get_haar_cascade_path() -> str:
    """
    Mengembalikan path file XML Haar Cascade.

    Prioritas:
    1. File bawaan OpenCV (``cv2.data.haarcascades``) -> paling portabel.
    2. File lokal di root proyek (jika pengguna menyediakan sendiri).

    Raises:
        FileNotFoundError: Jika kedua lokasi tidak ditemukan.
    """
    bundled = Path(cv2.data.haarcascades) / HAAR_CASCADE_FILENAME
    if bundled.is_file():
        return str(bundled)

    local = ROOT / HAAR_CASCADE_FILENAME
    if local.is_file():
        return str(local)

    raise FileNotFoundError(
        f"Haar cascade '{HAAR_CASCADE_FILENAME}' tidak ditemukan. "
        "Pasang opencv-contrib-python atau letakkan file XML di root proyek."
    )
