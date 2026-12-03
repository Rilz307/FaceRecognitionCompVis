"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Aplikasi real-time ini memproses data wajah secara lokal untuk penelitian
akademis. Penggunaan pada subjek manusia memerlukan informed consent tertulis.
Tidak ada citra/video yang dikirim ke server eksternal.

realtime_app.py -- Aplikasi presensi wajah real-time.

Fitur:
  - Switch algoritma live: [e] Eigen, [f] Fisher, [l] LBPH, [q] quit
  - Overlay: bbox, nama, ID, distance, threshold, FPS, latency deteksi/recognition
  - Threshold dimuat dari logs/best_thresholds.csv (fallback config.py)
  - Presensi dicatat ke logs/attendance_log.csv dengan cooldown per ID
  - Opsional log eksperimen terkontrol ke logs/experiment_results.csv

Contoh:
  python realtime_app.py
  python realtime_app.py --distance_cm 60 --lighting normal --yaw 0 --log-experiment
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from datetime import datetime
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

import config as cfg
from detector import FaceDetector
from preprocessing import preprocess_face
from utils import (
    check_cv2_face,
    ensure_directories,
    load_best_thresholds,
    metadata_for_id,
    read_students,
    write_csv_row,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime face recognition attendance app.")
    parser.add_argument("--camera", type=int, default=0, help="Index webcam.")
    parser.add_argument("--algorithm", choices=list(cfg.ALGORITHMS.keys()), default=cfg.DEFAULT_ALGORITHM)
    parser.add_argument("--distance_cm", type=float, default=-1, help="Jarak subjek ke kamera (cm), untuk log eksperimen.")
    parser.add_argument("--lighting", default="unknown", help="Kondisi pencahayaan: bright/normal/dim.")
    parser.add_argument("--yaw", type=float, default=0.0, help="Sudut yaw wajah (derajat), untuk log eksperimen.")
    parser.add_argument("--log-experiment", action="store_true", help="Aktifkan pencatatan experiment_results.csv.")
    parser.add_argument("--no-attendance", action="store_true", help="Nonaktifkan pencatatan attendance_log.csv.")
    return parser.parse_args()


def load_recognizers() -> Dict[str, cv2.face_FaceRecognizer]:
    """Memuat semua model .yml yang tersedia. Key = algo key (e/f/l)."""
    recognizers: Dict[str, cv2.face_FaceRecognizer] = {}
    for k, spec in cfg.ALGORITHMS.items():
        path = spec["model_path"]
        if not path.exists():
            print(f"[realtime] Model {spec['name']} tidak ditemukan: {path} (lewati)")
            continue
        try:
            if spec["key"] == "eigen":
                rec = cv2.face.EigenFaceRecognizer_create()
            elif spec["key"] == "fisher":
                rec = cv2.face.FisherFaceRecognizer_create()
            else:
                rec = cv2.face.LBPHFaceRecognizer_create()
            rec.read(str(path))
            recognizers[k] = rec
            print(f"[realtime] Model dimuat: {spec['name']} ({path})")
        except cv2.error as exc:
            print(f"[realtime] Gagal memuat {spec['name']}: {exc}")
    return recognizers


def draw_label(frame: np.ndarray, text: str, org: Tuple[int, int],
               color=(255, 255, 255), scale=0.55, thickness=1) -> None:
    """Gambar teks dengan background gelap agar terbaca."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    cv2.rectangle(frame, (x, y - th - baseline - 4), (x + tw + 4, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 2, y - 2), font, scale, color, thickness, cv2.LINE_AA)


def main() -> None:
    args = _parse_args()
    ensure_directories()
    check_cv2_face()

    try:
        detector = FaceDetector()
    except IOError as exc:
        print(f"[realtime] Error: {exc}")
        raise SystemExit(1) from exc

    recognizers = load_recognizers()
    if not recognizers:
        print("[realtime] Tidak ada model yang bisa dimuat. Jalankan train_models.py dulu.")
        raise SystemExit(1)

    # Thresholds: dari best_thresholds.csv, fallback ke config
    thresholds = load_best_thresholds()  # key: eigen/fisher/lbph -> float
    print("[realtime] Threshold aktif (distance; <= threshold = diterima):")
    for spec in cfg.ALGORITHMS.values():
        print(f"  - {spec['name']}: {thresholds.get(spec['key'], spec['default_threshold']):.2f}")

    students = read_students()

    active = args.algorithm if args.algorithm in recognizers else next(iter(recognizers.keys()))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[realtime] Error: Webcam index {args.camera} tidak bisa dibuka.")
        raise SystemExit(1)

    last_attendance: Dict[int, float] = {}
    fps_ema: Optional[float] = None
    frame_times: deque[float] = deque(maxlen=30)

    print("[realtime] Kontrol: [e]=Eigen [f]=Fisher [l]=LBPH [q]=Quit")
    if args.log_experiment:
        print(f"[realtime] Logging eksperimen AKTIF -> {cfg.EXPERIMENT_CSV}")
        print(f"           kondisi: jarak={args.distance_cm}cm, lighting={args.lighting}, yaw={args.yaw}")

    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print("[realtime] Gagal membaca frame.")
                break

            # --- Stage 1: Detection ---
            t_det0 = time.perf_counter()
            detections = detector.detect(frame)
            t_det1 = time.perf_counter()
            det_ms = (t_det1 - t_det0) * 1000.0

            spec = cfg.ALGORITHMS[active]
            algo_key = spec["key"]
            algo_name = spec["name"]
            threshold = float(thresholds.get(algo_key, spec["default_threshold"]))
            recognizer = recognizers.get(active)

            rec_ms_total = 0.0
            for (x, y, w, h) in detections:
                roi = frame[y : y + h, x : x + w]
                if roi.size == 0:
                    continue

                # --- Stage 2: Recognition ---
                t_rec0 = time.perf_counter()
                try:
                    face = preprocess_face(roi, size=cfg.FACE_SIZE)
                    pred_id, distance = recognizer.predict(face)
                    pred_id = int(pred_id)
                    distance = float(distance)
                except cv2.error as exc:
                    print(f"[realtime] Predict error: {exc}")
                    continue
                finally:
                    t_rec1 = time.perf_counter()
                    rec_ms_total += (t_rec1 - t_rec0) * 1000.0

                accepted = distance <= threshold
                if accepted:
                    meta = metadata_for_id(pred_id, students)
                    name = meta["Nama"]
                    nim = meta["NIM"]
                    label = f"{name} ({nim})"
                    color = (0, 200, 0)
                    status = "recognized"
                else:
                    pred_id_display = -1
                    name = "Unknown / Unregistered"
                    nim = "-"
                    label = name
                    color = (0, 0, 255)
                    status = "unknown"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                draw_label(frame, label, (x, y - 8), color=color)
                draw_label(frame, f"dist={distance:.1f} thr={threshold:.1f}", (x, y + h + 18), color=(200, 200, 0))

                now = time.time()
                # Attendance logging (only accepted known subjects)
                if accepted and not args.no_attendance and meta.get("found", False):
                    last_t = last_attendance.get(pred_id, 0.0)
                    if (now - last_t) >= cfg.ATTENDANCE_COOLDOWN_SEC:
                        ts = datetime.now()
                        write_csv_row(
                            cfg.ATTENDANCE_CSV,
                            {
                                "ID": pred_id,
                                "Nama": name,
                                "Tanggal": ts.strftime("%Y-%m-%d"),
                                "Jam": ts.strftime("%H:%M:%S"),
                                "Algoritma": algo_name,
                                "Distance": f"{distance:.2f}",
                            },
                            cfg.ATTENDANCE_HEADER,
                        )
                        last_attendance[pred_id] = now
                        draw_label(frame, "Presensi dicatat", (x, y + h + 36), color=(0, 255, 255))

                # Experiment logging (setiap deteksi, jika mode aktif)
                if args.log_experiment:
                    ts = datetime.now()
                    write_csv_row(
                        cfg.EXPERIMENT_CSV,
                        {
                            "Waktu": ts.isoformat(timespec="milliseconds"),
                            "Jarak_cm": args.distance_cm,
                            "Pencahayaan": args.lighting,
                            "Sudut_Yaw": args.yaw,
                            "Algoritma": algo_name,
                            "Status_Prediksi": status,
                            "Distance": f"{distance:.2f}",
                            "FPS": f"{fps_ema:.2f}" if fps_ema else "",
                            "ProcessingTime_ms": "",  # diisi setelah frame selesai
                            "DetectionTime_ms": f"{det_ms:.2f}",
                            "RecognitionTime_ms": f"{rec_ms_total:.2f}",
                        },
                        cfg.EXPERIMENT_HEADER,
                    )

            # --- Frame timing & overlay ---
            t1 = time.perf_counter()
            frame_ms = (t1 - t0) * 1000.0
            inst_fps = 1.0 / (t1 - t0) if (t1 - t0) > 0 else 0.0
            fps_ema = inst_fps if fps_ema is None else (cfg.FPS_ALPHA * inst_fps + (1 - cfg.FPS_ALPHA) * fps_ema)
            frame_times.append(frame_ms)

            overlay_lines = [
                f"Algo: {algo_name} [e/f/l] | thr={threshold:.1f} | q=quit",
                f"FPS: {fps_ema:.1f} | frame: {frame_ms:.1f}ms | det: {det_ms:.1f}ms | rec: {rec_ms_total:.1f}ms",
                f"Faces: {len(detections)} | {cfg.ETHICS_NOTICE[:60]}",
            ]
            for i, line in enumerate(overlay_lines):
                draw_label(frame, line, (10, 22 + i * 22), color=(255, 255, 255), scale=0.5)

            cv2.imshow("FaceRecogAbsensi - Realtime", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("e"), ord("f"), ord("l")):
                k = chr(key)
                if k in recognizers:
                    active = k
                    print(f"[realtime] Algoritma aktif: {cfg.ALGORITHMS[active]['name']}")
                else:
                    print(f"[realtime] Model untuk '{k}' belum dimuat/dilatih.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[realtime] Selesai.")


if __name__ == "__main__":
    main()
