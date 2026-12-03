"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Pengambilan citra wajah WAJIB dilakukan dengan informed consent tertulis dari
responden. Data disimpan lokal di folder dataset/ untuk penelitian akademis.
Jangan mengumpulkan citra tanpa izin eksplisit.

capture_dataset.py -- Pendaftaran dataset wajah via webcam.

Mode:
  1. Subjek terdaftar:
       python capture_dataset.py --name "Andi" --nim "220101001"
     - Membuat/menambah mapping di logs/students.csv
     - Menyimpan 50 sampel: 40 train, 10 test (split interleaved)

  2. Subjek impostor/tidak terdaftar:
       python capture_dataset.py --impostor --label "orang_luar_1"
     - Menyimpan ke dataset/impostor/<label>/
     - TIDAK menulis ke students.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

import config as cfg
from detector import FaceDetector
from utils import (
    append_student,
    check_cv2_face,
    ensure_directories,
    next_integer_id,
    read_students,
    safe_name,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture dataset wajah untuk FaceRecogAbsensi.")
    parser.add_argument("--name", help="Nama subjek terdaftar.")
    parser.add_argument("--nim", help="NIM/identitas unik subjek terdaftar.")
    parser.add_argument("--impostor", action="store_true", help="Mode capture impostor (tidak masuk students.csv).")
    parser.add_argument("--label", help="Label folder impostor, mis. orang_luar_1.")
    parser.add_argument("--samples", type=int, default=cfg.CAPTURE_SAMPLES, help="Jumlah total sampel (default: 50).")
    parser.add_argument("--camera", type=int, default=0, help="Index webcam (default: 0).")
    return parser.parse_args()


def _resolve_subject(args: argparse.Namespace) -> dict:
    """
    Menentukan target penyimpanan berdasarkan mode.

    Returns:
        Dict berisi mode, label tampilan, train_dir, test_dir (opsional), integer_id.
    """
    ensure_directories()

    if args.impostor:
        label = safe_name(args.label or f"impostor_{int(time.time())}")
        target = cfg.IMPOSTOR_DIR / label
        target.mkdir(parents=True, exist_ok=True)
        return {
            "mode": "impostor",
            "display": f"IMPOSTOR:{label}",
            "integer_id": None,
            "train_dir": target,
            "test_dir": None,  # impostor tidak di-split train/test
        }

    if not args.name or not args.nim:
        raise ValueError("Mode subjek terdaftar membutuhkan --name dan --nim.")

    students = read_students()
    nim = str(args.nim).strip()
    name = str(args.name).strip()

    existing = students.loc[students["NIM"].astype(str) == nim]
    if not existing.empty:
        integer_id = int(existing.iloc[0]["Integer_ID"])
        name = str(existing.iloc[0]["Nama"])
        print(f"[capture] NIM {nim} sudah terdaftar sebagai ID {integer_id} ({name}). Melanjutkan capture.")
    else:
        integer_id = next_integer_id(students)
        append_student(integer_id, nim, name)
        print(f"[capture] Subjek baru terdaftar: ID={integer_id}, NIM={nim}, Nama={name}")

    train_dir = cfg.TRAIN_DIR / str(integer_id)
    test_dir = cfg.TEST_DIR / str(integer_id)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    return {
        "mode": "subject",
        "display": f"{name} (ID={integer_id}, NIM={nim})",
        "integer_id": integer_id,
        "train_dir": train_dir,
        "test_dir": test_dir,
    }


def _target_dir_for_index(index: int, total: int, info: dict) -> Path:
    """
    Menentukan folder simpan untuk sampel ke-index.

    Subjek terdaftar: split interleaved 80/20.
    Pola: setiap sampel ke-i (0-based), jika (i % 5 == 4) -> test, else train.
    Untuk total=50 ini menghasilkan 10 test, 40 train, tersebar merata.
    """
    if info["mode"] == "impostor":
        return info["train_dir"]
    if (index % 5) == 4:
        return info["test_dir"]
    return info["train_dir"]


def main() -> None:
    args = _parse_args()
    ensure_directories()
    check_cv2_face()

    try:
        target = _resolve_subject(args)
    except ValueError as exc:
        print(f"[capture] Error: {exc}")
        raise SystemExit(2) from exc

    try:
        detector = FaceDetector()
    except IOError as exc:
        print(f"[capture] Error: {exc}")
        raise SystemExit(1) from exc

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[capture] Error: Webcam index {args.camera} tidak bisa dibuka.")
        raise SystemExit(1)

    total = max(1, int(args.samples))
    captured = 0
    last_capture_time = 0.0
    print(f"[capture] Target: {target['display']}")
    print(f"[capture] Ambil {total} sampel. Tekan ESC untuk batal.")
    print(f"[capture] {cfg.ETHICS_NOTICE}")

    try:
        while captured < total:
            ok, frame = cap.read()
            if not ok:
                print("[capture] Gagal membaca frame dari webcam.")
                break

            detections = detector.detect_and_preprocess(frame)
            display = frame.copy()

            for det in detections[:1]:  # ambil wajah terbesar saja
                x, y, w, h = det["box"]  # type: ignore[index]
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 0), 2)

            info_lines = [
                f"Subjek: {target['display']}",
                f"Sampel: {captured}/{total}",
                "ESC = batal",
            ]
            for i, line in enumerate(info_lines):
                cv2.putText(
                    display, line, (10, 25 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
                )

            cv2.imshow("Capture Dataset - FaceRecogAbsensi", display)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                print("[capture] Dibatalkan oleh pengguna.")
                break

            now = time.time()
            if detections and (now - last_capture_time) >= cfg.CAPTURE_DELAY_SEC:
                det = detections[0]
                face = det["face"]  # type: ignore[index]
                out_dir = _target_dir_for_index(captured, total, target)
                out_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{safe_name(str(target['integer_id'] or target['display']))}_{captured + 1:03d}.jpg"
                out_path = out_dir / filename
                # face sudah 100x100 uint8 grayscale; simpan langsung
                cv2.imwrite(str(out_path), face)
                captured += 1
                last_capture_time = now
                split_name = "impostor" if target["mode"] == "impostor" else out_dir.parent.name + "/" + out_dir.name
                print(f"[capture] [{captured}/{total}] tersimpan: {out_path}")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if target["mode"] == "subject":
        train_count = len(list(target["train_dir"].glob("*.jpg")))
        test_count = len(list(target["test_dir"].glob("*.jpg"))) if target["test_dir"] else 0
        print(f"[capture] Selesai. train={train_count}, test={test_count}, total={train_count + test_count}")
    else:
        total_count = len(list(target["train_dir"].glob("*.jpg")))
        print(f"[capture] Selesai. impostor samples={total_count} di {target['train_dir']}")


if __name__ == "__main__":
    main()
