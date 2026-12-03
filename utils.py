"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Data wajah dikumpulkan dengan informed consent tertulis, digunakan hanya untuk
penelitian akademis, dan disimpan secara lokal. Lihat README.md untuk detail.

utils.py -- Utilitas bersama: pengecekan environment, folder, CSV, dan ID mapping.
"""
from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import cv2
import numpy as np
import pandas as pd

import config as cfg

ETHICS_NOTICE = (
    "Data biometrik dikumpulkan dengan informed consent tertulis dan hanya "
    "digunakan untuk penelitian akademis (penyimpanan lokal)."
)


# --------------------------------------------------------------------------- #
# Environment & filesystem
# --------------------------------------------------------------------------- #
def check_cv2_face() -> bool:
    """
    Memastikan modul ``cv2.face`` tersedia.

    ``cv2.face`` tidak ada di paket ``opencv-python`` biasa. Fungsi ini
    menghasilkan pesan yang dapat ditindaklanjuti而非 error modul yang samar.

    Returns:
        True jika modul tersedia.

    Raises:
        RuntimeError: Jika ``cv2.face`` tidak ditemukan.
    """
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "Modul cv2.face tidak ditemukan. Jalankan: "
            "pip uninstall -y opencv-python opencv-contrib-python && "
            "pip install 'opencv-contrib-python>=4.5.5.64,<=4.8.1.78'"
        )
    return True


def ensure_directories() -> None:
    """Membuat seluruh folder proyek jika belum ada (idempoten)."""
    for directory in (
        cfg.TRAIN_DIR,
        cfg.TEST_DIR,
        cfg.IMPOSTOR_DIR,
        cfg.MODELS_DIR,
        cfg.LOGS_DIR,
        cfg.FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def safe_name(value: str) -> str:
    """
    Mengubah string menjadi nama folder/file yang aman untuk lintas platform.

    Karakter Unicode (mis. huruf dengan aksen) tetap dipertahankan.
    """
    cleaned = re.sub(r"[^\w.\-]+", "_", str(value).strip(), flags=re.UNICODE)
    return cleaned.strip("._") or "unknown"


def imread_gray(path: Path | str) -> Optional[np.ndarray]:
    """Membaca citra sebagai grayscale; mengembalikan None jika gagal."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return image if image is not None else None


# --------------------------------------------------------------------------- #
# CSV helpers
# --------------------------------------------------------------------------- #
def write_csv_row(path: Path | str, row: Mapping[str, Any], header: Iterable[str]) -> None:
    """
    Menambahkan satu baris ke file CSV, membuat header otomatis jika file baru.

    Args:
        path: Path file CSV.
        row: Mapping nama kolom -> nilai.
        header: Daftar kolom yang diharapkan.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header_list = list(header)
    need_header = not target.exists() or target.stat().st_size == 0

    with target.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header_list, extrasaction="ignore")
        if need_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in header_list})


def write_csv_table(path: Path | str, rows: Iterable[Mapping[str, Any]], header: Iterable[str]) -> None:
    """Menimpa file CSV dengan sekumpulan baris (digunakan untuk ringkasan)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header_list = list(header)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header_list, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in header_list})


# --------------------------------------------------------------------------- #
# students.csv & ID mapping
# --------------------------------------------------------------------------- #
def read_students() -> pd.DataFrame:
    """
    Membaca ``logs/students.csv``.

    File dibuat otomatis dengan header yang benar jika belum ada. Kolom
    ``Integer_ID`` selalu dikonversi ke numeric agar mapping tidak meleset.

    Returns:
        DataFrame dengan kolom cfg.STUDENTS_HEADER.
    """
    ensure_directories()
    if not cfg.STUDENTS_CSV.exists() or cfg.STUDENTS_CSV.stat().st_size == 0:
        write_csv_table(cfg.STUDENTS_CSV, [], cfg.STUDENTS_HEADER)

    frame = pd.read_csv(cfg.STUDENTS_CSV, dtype={"NIM": str})
    for column in cfg.STUDENTS_HEADER:
        if column not in frame.columns:
            frame[column] = pd.Series(dtype="object")

    if frame.empty:
        return pd.DataFrame(columns=cfg.STUDENTS_HEADER)

    frame["Integer_ID"] = pd.to_numeric(frame["Integer_ID"], errors="coerce")
    frame = frame.dropna(subset=["Integer_ID"])
    frame["Integer_ID"] = frame["Integer_ID"].astype(int)
    return frame.reset_index(drop=True)


def next_integer_id(frame: pd.DataFrame) -> int:
    """Menghasilkan ID baru = max(ID existing) + 1 (aman jika ada baris dihapus)."""
    if frame.empty or "Integer_ID" not in frame.columns:
        return 1
    return int(frame["Integer_ID"].max()) + 1


def append_student(integer_id: int, nim: str, nama: str) -> pd.DataFrame:
    """Menyimpan mapping satu subjek baru ke students.csv dan mengembalikan isi terbaru."""
    write_csv_row(
        cfg.STUDENTS_CSV,
        {
            "Integer_ID": integer_id,
            "NIM": nim,
            "Nama": nama,
            "Tanggal_Daftar": datetime.now().strftime("%Y-%m-%d"),
        },
        cfg.STUDENTS_HEADER,
    )
    return read_students()


def metadata_for_id(integer_id: int, frame: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Mapping Integer_ID -> metadata asli (NIM, Nama).

    PENTING: lookup dilakukan berdasarkan nilai kolom ``Integer_ID``,
    BUKAN ``iloc`` (positional), agar tidak terjadi off-by-one saat ID
    dimulai dari 1 atau ada ID yang dihapus.

    Returns:
        Dict berisi ``found``, ``NIM``, dan ``Nama``.
    """
    if frame is None:
        frame = read_students()

    if frame.empty:
        return {"found": False, "NIM": "-", "Nama": f"ID_{integer_id}"}

    match = frame.loc[frame["Integer_ID"] == int(integer_id)]
    if match.empty:
        return {"found": False, "NIM": "-", "Nama": f"ID_{integer_id}"}

    row = match.iloc[0]
    return {
        "found": True,
        "NIM": str(row.get("NIM", "-")),
        "Nama": str(row.get("Nama", f"ID_{integer_id}")),
    }


# --------------------------------------------------------------------------- #
# Threshold hasil tuning (jembatan evaluator -> realtime_app)
# --------------------------------------------------------------------------- #
def save_best_thresholds(records: Iterable[Mapping[str, Any]]) -> None:
    """Menimpa ``logs/best_thresholds.csv`` dengan threshold terbaik tiap algoritma."""
    ensure_directories()
    write_csv_table(cfg.BEST_THRESHOLDS_CSV, records, cfg.BEST_THRESHOLDS_HEADER)


def load_best_thresholds() -> Dict[str, float]:
    """
    Membaca threshold operasional (FAR <= 1%) hasil tuning.

    Fallback urutan: Threshold_FAR1 -> Threshold_EER -> config default.
    Mengembalikan dict ber-key ``eigen``/``fisher``/``lbph``.
    """
    result = {
        spec["key"]: float(spec["default_threshold"])
        for spec in cfg.ALGORITHMS.values()
    }
    if not cfg.BEST_THRESHOLDS_CSV.exists() or cfg.BEST_THRESHOLDS_CSV.stat().st_size == 0:
        return result

    try:
        frame = pd.read_csv(cfg.BEST_THRESHOLDS_CSV)
        if frame.empty:
            return result
        for _, row in frame.iterrows():
            name = str(row.get("Algoritma", "")).lower()
            key = next(
                (spec["key"] for spec in cfg.ALGORITHMS.values()
                 if spec["key"] == name or spec["name"].lower() == name),
                None,
            )
            if key is None:
                continue
            for column in ("Threshold_FAR1", "Threshold_EER"):
                value = pd.to_numeric(row.get(column), errors="coerce")
                if pd.notna(value):
                    result[key] = float(value)
                    break
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"[utils] Peringatan: gagal membaca best_thresholds.csv ({exc}); pakai default.")

    return result
