"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Deteksi wajah dilakukan lokal pada citra yang dikumpulkan dengan informed
consent tertulis untuk kepentingan penelitian akademis.

detector.py -- Deteksi wajah Haar Cascade & metrik keberhasilan deteksi.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

import config as cfg
from preprocessing import preprocess_face


class FaceDetector:
    """Wrapper Haar Cascade dengan konfigurasi terpusat dari config.py."""

    def __init__(
        self,
        cascade_path: str | None = None,
        scale_factor: float = cfg.SCALE_FACTOR,
        min_neighbors: int = cfg.MIN_NEIGHBORS,
        min_size: Tuple[int, int] = cfg.MIN_SIZE,
    ) -> None:
        self.cascade_path = cascade_path or cfg.get_haar_cascade_path()
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

        self.cascade = cv2.CascadeClassifier(self.cascade_path)
        if self.cascade.empty():
            raise IOError(
                f"Gagal memuat Haar Cascade dari: {self.cascade_path}. "
                "Pastikan opencv-contrib-python terpasang dengan benar."
            )

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Mendeteksi wajah pada frame BGR.

        Returns:
            List koordinat ``(x, y, w, h)``.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        if len(faces) == 0:
            return []
        # Urutkan wajah terbesar dulu agar pilihan default konsisten.
        return sorted((tuple(map(int, f)) for f in faces), key=lambda b: b[2] * b[3], reverse=True)

    def detect_and_preprocess(self, frame_bgr: np.ndarray) -> List[Dict[str, object]]:
        """
        Deteksi wajah lalu kembalikan ROI mentah dan versi preprocessed.

        Returns:
            List dict berisi ``box``, ``gray_raw``, dan ``face`` (100x100 uint8).
        """
        results: List[Dict[str, object]] = []
        for (x, y, w, h) in self.detect(frame_bgr):
            roi = frame_bgr[y : y + h, x : x + w]
            if roi.size == 0:
                continue
            face = preprocess_face(roi, size=cfg.FACE_SIZE)
            gray_raw = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            results.append({"box": (x, y, w, h), "gray_raw": gray_raw, "face": face})
        return results


def measure_detection_success_rate(
    image_paths: List[Path],
    detector: FaceDetector | None = None,
) -> Dict[str, float]:
    """
    Mengukur keberhasilan deteksi wajah secara TERPISAH dari recognition.

    Formula:
        Detection Success Rate = (Jumlah Wajah Terdeteksi / Total Citra Uji) * 100%

    Satu citra dihitung "detected" jika minimal 1 wajah ditemukan.

    Args:
        image_paths: Daftar path citra uji.
        detector: Instance FaceDetector (dibuat otomatis jika None).

    Returns:
        Dict berisi total, detected, missed, dan detection_rate_pct.
    """
    det = detector or FaceDetector()
    total = len(image_paths)
    detected = 0

    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        if det.detect(image):
            detected += 1

    missed = total - detected
    rate = (detected / total * 100.0) if total else 0.0
    return {
        "total_images": float(total),
        "detected_images": float(detected),
        "missed_images": float(missed),
        "detection_rate_pct": float(rate),
    }
