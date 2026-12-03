"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Model dilatih hanya dari data yang dikumpulkan dengan informed consent tertulis
untuk kepentingan penelitian akademis. Data disimpan lokal.

train_models.py -- Melatih 3 recognizer OpenCV dari folder dataset/train/.

Output:
  - models/trainer_eigen.yml
  - models/trainer_fisher.yml
  - models/trainer_lbph.yml

Aturan penting:
  - Hanya membaca dataset/train/ (bukan test/impostor) untuk mencegah leakage.
  - Semua wajah dipreprocess via preprocessing.preprocess_file() -> 100x100 uint8.
  - Label adalah Integer_ID (np.int32) sesuai syarat cv2.face.
  - FisherFace di-skip jika subjek < 2 atau ada kelas dengan < 2 sampel.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

import config as cfg
from preprocessing import preprocess_file
from utils import check_cv2_face, ensure_directories, read_students


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latih model Eigenfaces, Fisherfaces, LBPH.")
    parser.add_argument("--train-dir", type=Path, default=cfg.TRAIN_DIR, help="Folder data latih.")
    parser.add_argument("--models-dir", type=Path, default=cfg.MODELS_DIR, help="Folder output model.")
    return parser.parse_args()


def load_training_data(train_dir: Path) -> Tuple[List[np.ndarray], List[int], Dict[int, int]]:
    """
    Memuat data latih dari ``dataset/train/<integer_id>/*``.

    Returns:
        faces: list citra grayscale 100x100 uint8.
        labels: list Integer_ID int32-compatible.
        per_class: hitungan sampel per label.

    Raises:
        FileNotFoundError: Jika folder train tidak ada/kosong.
        ValueError: Jika tidak ada sampel valid.
    """
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Folder train tidak ditemukan: {train_dir}. "
            "Jalankan capture_dataset.py terlebih dahulu."
        )

    faces: List[np.ndarray] = []
    labels: List[int] = []
    per_class: Dict[int, int] = {}

    subject_dirs = sorted(
        [p for p in train_dir.iterdir() if p.is_dir()],
        key=lambda p: int(p.name) if p.name.isdigit() else p.name,
    )

    for subject_dir in subject_dirs:
        try:
            label = int(subject_dir.name)
        except ValueError:
            print(f"[train] Lewati folder non-integer: {subject_dir.name}")
            continue

        image_paths = sorted(
            [p for p in subject_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )
        for image_path in image_paths:
            face = preprocess_file(image_path, size=cfg.FACE_SIZE)
            if face is None:
                continue
            if face.shape != (cfg.FACE_SIZE[1], cfg.FACE_SIZE[0]):
                print(f"[train] Lewati {image_path}: dimensi tidak {cfg.FACE_SIZE}.")
                continue
            faces.append(face)
            labels.append(label)
            per_class[label] = per_class.get(label, 0) + 1

    if not faces:
        raise ValueError(
            f"Tidak ada sampel valid di {train_dir}. "
            "Pastikan capture_dataset.py sudah dijalankan dan menghasilkan foto."
        )

    return faces, labels, per_class


def _make_recognizer(key: str):
    """Factory recognizer OpenCV berdasarkan key algoritma."""
    if key == "eigen":
        return cv2.face.EigenFaceRecognizer_create()
    if key == "fisher":
        return cv2.face.FisherFaceRecognizer_create()
    if key == "lbph":
        # Parameter LBPH eksplisit untuk reproduksibilitas ilmiah.
        return cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    raise ValueError(f"Algoritma tidak dikenal: {key}")


def _can_train(key: str, per_class: Dict[int, int]) -> Tuple[bool, str]:
    """
    Memeriksa prasyarat training per algoritma.

    FisherFace memerlukan >=2 kelas. EigenFace juga praktis memerlukan >=1 kelas,
    tapi kami tetap izinkan; LBPH bisa 1 kelas. FisherFace lebih ketat: perlu
    variasi antar kelas (LDA) dan sampel yang memadai.
    """
    num_classes = len(per_class)
    if num_classes == 0:
        return False, "Tidak ada kelas."

    if key == "fisher":
        if num_classes < 2:
            return False, (
                "FisherFace membutuhkan minimal 2 subjek terdaftar. "
                f"Saat ini hanya {num_classes} subjek. Tambahkan subjek lalu jalankan ulang."
            )
        small_classes = [k for k, v in per_class.items() if v < 2]
        if small_classes:
            return False, (
                f"FisherFace membutuhkan >=2 sampel per kelas. Kelas kurang sampel: {small_classes}"
            )
    return True, ""


def train_all(train_dir: Path = cfg.TRAIN_DIR, models_dir: Path = cfg.MODELS_DIR) -> Dict[str, dict]:
    """
    Melatih semua model yang memenuhi prasyarat.

    Returns:
        Ringkasan status per algoritma.
    """
    ensure_directories()
    check_cv2_face()

    faces, labels, per_class = load_training_data(train_dir)
    labels_np = np.array(labels, dtype=np.int32)

    models_dir.mkdir(parents=True, exist_ok=True)
    students = read_students()
    known_ids = set(students["Integer_ID"].astype(int).tolist()) if not students.empty else set()
    unknown_labels = sorted(set(per_class.keys()) - known_ids)
    if unknown_labels:
        print(
            f"[train] Peringatan: label {unknown_labels} ada di folder train tetapi tidak ada di students.csv. "
            "Model tetap dilatih, tapi nama tidak bisa ditampilkan saat inferensi."
        )

    print(f"[train] Total sampel: {len(faces)} | Total kelas: {len(per_class)}")
    for label, count in sorted(per_class.items()):
        print(f"  - ID {label}: {count} sampel")

    summary: Dict[str, dict] = {}
    for spec in cfg.ALGORITHMS.values():
        key = spec["key"]
        model_path = Path(spec["model_path"])
        ok, reason = _can_train(key, per_class)
        if not ok:
            print(f"[train] SKIP {spec['name']}: {reason}")
            summary[key] = {"status": "skipped", "reason": reason, "path": str(model_path)}
            continue

        print(f"[train] Melatih {spec['name']} ...")
        recognizer = _make_recognizer(key)
        try:
            recognizer.train(faces, labels_np)
            recognizer.write(str(model_path))
            print(f"[train] Tersimpan: {model_path}")
            summary[key] = {
                "status": "trained",
                "path": str(model_path),
                "samples": len(faces),
                "classes": len(per_class),
            }
        except cv2.error as exc:
            print(f"[train] GAGAL {spec['name']}: {exc}")
            summary[key] = {"status": "failed", "reason": str(exc), "path": str(model_path)}

    return summary


def main() -> None:
    args = _parse_args()
    try:
        summary = train_all(train_dir=args.train_dir, models_dir=args.models_dir)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[train] Error: {exc}")
        raise SystemExit(1) from exc

    trained = [k for k, v in summary.items() if v.get("status") == "trained"]
    if not trained:
        print("[train] Tidak ada model yang berhasil dilatih.")
        raise SystemExit(1)

    print(f"[train] Model siap: {', '.join(trained)}")


if __name__ == "__main__":
    main()
