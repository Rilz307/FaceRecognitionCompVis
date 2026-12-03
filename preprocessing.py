"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Citra wajah diproses secara lokal untuk keperluan penelitian akademis dengan
informed consent tertulis. Tidak ada data biometrik yang dikirim ke luar.

preprocessing.py -- Pipeline preprocessing citra wajah yang ketat & konsisten.

Kontrak output yang HARUS dipatuhi semua modul:
- grayscale uint8 (CV_8UC1)
- ukuran tepat 100x100 (FACE_SIZE dari config)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config as cfg


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Mengonversi citra ke grayscale CV_8UC1.

    Args:
        image: BGR (H, W, 3) atau sudah grayscale.

    Returns:
        Citra grayscale uint8.

    Raises:
        ValueError: Jika input tidak valid.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input citra tidak valid (None atau bukan numpy array).")

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Format citra tidak didukung: ndim={image.ndim} shape={image.shape}")

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def apply_histogram_equalization(gray: np.ndarray) -> np.ndarray:
    """
    Menyeimbangkan pencahayaan dengan histogram equalization.

    Args:
        gray: Citra grayscale uint8.

    Returns:
        Citra grayscale uint8 setelah equalizeHist.
    """
    if gray.ndim != 2:
        gray = to_grayscale(gray)
    return cv2.equalizeHist(gray.astype(np.uint8, copy=False))


def resize_face(face: np.ndarray, size: tuple[int, int] = cfg.FACE_SIZE) -> np.ndarray:
    """
    Resize citra wajah ke ukuran standar yang KETAT.

    Eigenfaces & Fisherfaces akan crash jika dimensi train dan inferensi
    berbeda satu piksel pun. Fungsi ini menjamin output size yang sama.

    Args:
        face: Citra wajah (grayscale atau BGR).
        size: (width, height) target.

    Returns:
        Citra grayscale uint8 berukuran tepat `size`.
    """
    gray = to_grayscale(face)
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.uint8, copy=False)


def preprocess_face(face: np.ndarray, size: tuple[int, int] = cfg.FACE_SIZE) -> np.ndarray:
    """
    Pipeline preprocessing lengkap: grayscale -> equalizeHist -> resize.

    Ini adalah SATU-SATUNYA jalur preprocessing yang boleh dipakai oleh
    capture, training, evaluator, dan realtime app demi konsistensi.

    Args:
        face: Citra wajah hasil crop (BGR atau grayscale).
        size: Resolusi target.

    Returns:
        Wajah grayscale uint8 100x100, siap masuk recognizer.
    """
    gray = to_grayscale(face)
    equalized = apply_histogram_equalization(gray)
    return resize_face(equalized, size=size)


def preprocess_file(path: Path | str, size: tuple[int, int] = cfg.FACE_SIZE) -> Optional[np.ndarray]:
    """
    Membaca file gambar dan menjalankan pipeline preprocessing.

    Mengembalikan None jika file tidak bisa dibaca (alih-alih crash).
    """
    image = cv2.imread(str(path))
    if image is None:
        print(f"[preprocessing] Gagal membaca gambar: {path}")
        return None
    try:
        return preprocess_face(image, size=size)
    except ValueError as exc:
        print(f"[preprocessing] Gagal memproses {path}: {exc}")
        return None
