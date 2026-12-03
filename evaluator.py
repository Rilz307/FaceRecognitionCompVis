"""
ETIKA & KEBIJAKAN DATA BIOMETRIK
--------------------------------
Evaluasi dilakukan pada data yang dikumpulkan dengan informed consent tertulis
untuk kepentingan penelitian akademis. Data diproses dan disimpan secara lokal.

evaluator.py -- Evaluasi offline/hold-out untuk 3 algoritma face recognition.

Metrik:
  - Detection Success Rate (terpisah, via Haar Cascade)
  - Per identitas (data test terdaftar): Accuracy, Precision, Recall, F1
  - Biometrik (genuine + impostor): FAR, FRR, GAR, EER
  - Threshold Tuning: sweep grid -> pilih EER, laporkan juga FAR <= 1%

Definisi penting:
  - Genuine sample = citra dari dataset/test/<id_terdaftar>
  - Impostor sample = citra dari dataset/impostor/*
  - Prediksi diterima (accepted) jika distance <= threshold dan ID != Unknown
  - FRR event: genuine yang ditolak (Unknown) ATAU salah dikenali sebagai ID lain
  - FAR event: impostor yang diterima sebagai ID terdaftar mana pun
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # backend non-interaktif, aman untuk server/headless
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import accuracy_score, precision_recall_fscore_support  # noqa: E402

import config as cfg
from detector import FaceDetector, measure_detection_success_rate
from preprocessing import preprocess_file
from utils import (
    check_cv2_face,
    ensure_directories,
    load_best_thresholds,
    read_students,
    save_best_thresholds,
    write_csv_table,
)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_labeled_faces(root: Path, label_mode: str) -> Tuple[List[np.ndarray], List[int], List[Path]]:
    """
    Memuat wajah dari struktur folder.

    Args:
        root: Folder akar (dataset/test atau dataset/impostor).
        label_mode: "registered" -> nama folder adalah Integer_ID;
                    "impostor"   -> label -1.

    Returns:
        faces, labels, paths
    """
    faces: List[np.ndarray] = []
    labels: List[int] = []
    paths: List[Path] = []

    if not root.exists():
        return faces, labels, paths

    subdirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    for subdir in subdirs:
        if label_mode == "registered":
            try:
                label = int(subdir.name)
            except ValueError:
                print(f"[eval] Lewati folder non-integer di {root}: {subdir.name}")
                continue
        else:
            label = -1

        for img_path in sorted(subdir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            face = preprocess_file(img_path, size=cfg.FACE_SIZE)
            if face is None:
                continue
            faces.append(face)
            labels.append(label)
            paths.append(img_path)

    return faces, labels, paths


def load_model(model_path: Path):
    """Membaca model .yml recognizer. Return None jika tidak ada/gagal."""
    if not model_path.exists():
        return None
    # Tentukan tipe recognizer dari nama file
    name = model_path.name.lower()
    try:
        if "eigen" in name:
            recognizer = cv2.face.EigenFaceRecognizer_create()
        elif "fisher" in name:
            recognizer = cv2.face.FisherFaceRecognizer_create()
        elif "lbph" in name:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
        else:
            return None
        recognizer.read(str(model_path))
        return recognizer
    except cv2.error as exc:
        print(f"[eval] Gagal memuat model {model_path}: {exc}")
        return None


# --------------------------------------------------------------------------- #
# Prediction & metrics
# --------------------------------------------------------------------------- #
def predict_batch(recognizer, faces: Sequence[np.ndarray]) -> List[Tuple[int, float]]:
    """Mengembalikan (pred_label, distance) untuk setiap wajah."""
    results: List[Tuple[int, float]] = []
    for face in faces:
        try:
            pred_label, distance = recognizer.predict(face)
            results.append((int(pred_label), float(distance)))
        except cv2.error as exc:
            print(f"[eval] predict error: {exc}")
            results.append((-999, float("inf")))
    return results


def compute_rates(
    y_true: Sequence[int],
    raw_preds: Sequence[Tuple[int, float]],
    threshold: float,
) -> Dict[str, float]:
    """
    Hitung FAR, FRR, GAR, ACC pada threshold tertentu.

    Aturan:
      - genuine (y_true >= 0): accepted correct jika pred==true dan distance<=thr
        selain itu FR (termasuk salah ID atau Unknown).
      - impostor (y_true == -1): accepted sebagai ID mana pun jika distance<=thr -> FA.
    """
    total_genuine = 0
    total_impostor = 0
    correct_genuine = 0
    false_reject = 0
    false_accept = 0
    true_reject_impostor = 0

    for true_label, (pred_label, distance) in zip(y_true, raw_preds):
        accepted = distance <= threshold and pred_label >= 0
        if true_label >= 0:
            total_genuine += 1
            if accepted and pred_label == true_label:
                correct_genuine += 1
            else:
                false_reject += 1  # Unknown ATAU salah identitas
        else:
            total_impostor += 1
            if accepted:
                false_accept += 1
            else:
                true_reject_impostor += 1

    far = (false_accept / total_impostor * 100.0) if total_impostor else 0.0
    frr = (false_reject / total_genuine * 100.0) if total_genuine else 0.0
    gar = 100.0 - frr

    total = total_genuine + total_impostor
    correct_total = correct_genuine + true_reject_impostor
    acc = (correct_total / total * 100.0) if total else 0.0

    return {
        "Threshold": float(threshold),
        "FAR": far,
        "FRR": frr,
        "GAR": gar,
        "ACC": acc,
        "total_genuine": total_genuine,
        "total_impostor": total_impostor,
        "correct_genuine": correct_genuine,
        "false_reject": false_reject,
        "false_accept": false_accept,
        "true_reject_impostor": true_reject_impostor,
    }


def find_eer(sweep: pd.DataFrame) -> Tuple[float, float]:
    """
    Menemukan EER dari hasil sweep.

    Strategi: cari titik dengan |FAR-FRR| minimum; jika ada crossing antara dua
    titik bertetangga, lakukan interpolasi linear.
    """
    if sweep.empty:
        return float("nan"), float("nan")

    s = sweep.sort_values("Threshold").reset_index(drop=True)
    # 1) crossing interpolation
    for i in range(len(s) - 1):
        f1, r1, t1 = s.loc[i, "FAR"], s.loc[i, "FRR"], s.loc[i, "Threshold"]
        f2, r2, t2 = s.loc[i + 1, "FAR"], s.loc[i + 1, "FRR"], s.loc[i + 1, "Threshold"]
        d1 = f1 - r1
        d2 = f2 - r2
        if d1 == 0:
            return float(t1), float(f1)
        if d1 * d2 < 0:  # crossing
            # linear interpolation on FAR-FRR = 0
            ratio = d1 / (d1 - d2)
            t_eer = t1 + ratio * (t2 - t1)
            f_eer = f1 + ratio * (f2 - f1)
            r_eer = r1 + ratio * (r2 - r1)
            return float(t_eer), float((f_eer + r_eer) / 2.0)

    # 2) fallback: minimum absolute difference
    s["diff"] = (s["FAR"] - s["FRR"]).abs()
    idx = s["diff"].idxmin()
    row = s.loc[idx]
    eer = float((row["FAR"] + row["FRR"]) / 2.0)
    return float(row["Threshold"]), eer


def find_far_target(sweep: pd.DataFrame, target_far: float = cfg.FAR_TARGET_PCT) -> Optional[dict]:
    """Pilih threshold dengan FAR <= target, lalu FRR terkecil (paling permisif yang masih aman)."""
    if sweep.empty:
        return None
    candidates = sweep[sweep["FAR"] <= target_far]
    if candidates.empty:
        # fallback: ambil FAR minimum
        row = sweep.loc[sweep["FAR"].idxmin()]
    else:
        # di antara yang memenuhi FAR, ambil FRR terendah; jika tie, threshold terbesar (lebih permisif)
        min_frr = candidates["FRR"].min()
        candidates = candidates[candidates["FRR"] == min_frr]
        row = candidates.loc[candidates["Threshold"].idxmax()]
    return row.to_dict()


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def per_identity_report(
    y_true: Sequence[int],
    raw_preds: Sequence[Tuple[int, float]],
    threshold: float,
    students: pd.DataFrame,
) -> pd.DataFrame:
    """
    Laporan metrik per identitas pada data GENUINE saja.

    Prediksi di-map ke nama/ID; jika distance>threshold dianggap Unknown.
    Salah identitas (prediksi ID lain) dihitung sebagai FN untuk true class
    dan FP untuk predicted class.
    """
    genuine_idx = [i for i, t in enumerate(y_true) if t >= 0]
    if not genuine_idx:
        return pd.DataFrame()

    known_ids = sorted(set(int(y_true[i]) for i in genuine_idx))
    id_to_name = {}
    for kid in known_ids:
        meta = students.loc[students["Integer_ID"] == kid] if not students.empty else pd.DataFrame()
        id_to_name[kid] = str(meta.iloc[0]["Nama"]) if not meta.empty else f"ID_{kid}"

    y_true_names: List[str] = []
    y_pred_names: List[str] = []
    for i in genuine_idx:
        true_id = int(y_true[i])
        pred_id, distance = raw_preds[i]
        pred_ok = distance <= threshold and pred_id >= 0
        y_true_names.append(id_to_name.get(true_id, f"ID_{true_id}"))
        if pred_ok:
            y_pred_names.append(id_to_name.get(int(pred_id), f"ID_{int(pred_id)}"))
        else:
            y_pred_names.append("Unknown / Unregistered")

    labels = [id_to_name[k] for k in known_ids]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_names, y_pred_names, labels=labels, zero_division=0
    )
    acc = accuracy_score(y_true_names, y_pred_names) * 100.0

    rows = []
    for idx, label in enumerate(labels):
        rows.append({
            "Identitas": label,
            "Support": int(support[idx]),
            "Precision": round(float(precision[idx]) * 100.0, 2),
            "Recall": round(float(recall[idx]) * 100.0, 2),
            "F1-Score": round(float(f1[idx]) * 100.0, 2),
            "Accuracy_Global_Genuine": round(float(acc), 2),
        })
    return pd.DataFrame(rows)


def plot_far_frr(sweep: pd.DataFrame, algo_name: str, eer_t: float, eer_v: float,
                 far1_t: Optional[float], out_path: Path) -> None:
    """Menyimpan kurva FAR/FRR vs threshold ke PNG."""
    if sweep.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(sweep["Threshold"], sweep["FAR"], label="FAR (%)", color="#d62728", linewidth=2)
    ax.plot(sweep["Threshold"], sweep["FRR"], label="FRR (%)", color="#1f77b4", linewidth=2)
    if not np.isnan(eer_t):
        ax.axvline(eer_t, color="gray", linestyle="--", linewidth=1, label=f"EER thr={eer_t:.1f}")
        ax.scatter([eer_t], [eer_v], color="black", zorder=5, label=f"EER={eer_v:.2f}%")
    if far1_t is not None and not np.isnan(far1_t):
        ax.axvline(far1_t, color="green", linestyle=":", linewidth=1.2, label=f"FAR<=1% thr={far1_t:.1f}")
    ax.set_title(f"Kurva FAR/FRR - {algo_name}")
    ax.set_xlabel("Threshold (distance)")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main evaluation
# --------------------------------------------------------------------------- #
def evaluate_algorithm(
    spec: dict,
    y_true: List[int],
    faces: List[np.ndarray],
    students: pd.DataFrame,
    no_plot: bool = False,
) -> Optional[dict]:
    """Evaluasi satu algoritma: sweep, EER, FAR<=1%, per-identity, plot."""
    key = spec["key"]
    name = spec["name"]
    model_path = Path(spec["model_path"])
    recognizer = load_model(model_path)
    if recognizer is None:
        print(f"[eval] SKIP {name}: model tidak ditemukan/gagal dibaca ({model_path}).")
        return None

    raw_preds = predict_batch(recognizer, faces)
    sweep_rows = []
    for thr in spec["threshold_grid"]:
        rates = compute_rates(y_true, raw_preds, float(thr))
        sweep_rows.append(rates)

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.insert(0, "Algoritma", key)
    # Simpan sweep (append per algo nanti di main)
    write_csv_table(
        cfg.LOGS_DIR / f"threshold_sweep_{key}.csv",
        sweep_df.to_dict(orient="records"),
        cfg.THRESHOLD_SWEEP_HEADER,
    )

    eer_thr, eer_val = find_eer(sweep_df)
    far1 = find_far_target(sweep_df, target_far=cfg.FAR_TARGET_PCT)
    far1_thr = float(far1["Threshold"]) if far1 else float("nan")
    far1_far = float(far1["FAR"]) if far1 else float("nan")
    far1_frr = float(far1["FRR"]) if far1 else float("nan")

    # ACC at EER threshold (nearest grid point)
    if not np.isnan(eer_thr):
        nearest = sweep_df.iloc[(sweep_df["Threshold"] - eer_thr).abs().idxmin()]
        acc_eer = float(nearest["ACC"])
    else:
        acc_eer = float("nan")

    plot_path = cfg.FIGURES_DIR / f"far_frr_{key}.png"
    if not no_plot:
        plot_far_frr(sweep_df, name, eer_thr, eer_val, far1_thr if far1 else None, plot_path)

    # Per-identity report at operational threshold (FAR<=1%, fallback EER, fallback default)
    op_thr = far1_thr
    if np.isnan(op_thr):
        op_thr = eer_thr
    if np.isnan(op_thr):
        op_thr = float(spec["default_threshold"])

    identity_df = per_identity_report(y_true, raw_preds, op_thr, students)
    id_report_path = cfg.LOGS_DIR / f"per_identity_{key}.csv"
    if not identity_df.empty:
        identity_df.to_csv(id_report_path, index=False)

    best_record = {
        "Algoritma": key,
        "Threshold_EER": round(eer_thr, 4) if not np.isnan(eer_thr) else "",
        "EER": round(eer_val, 4) if not np.isnan(eer_val) else "",
        "Threshold_FAR1": round(far1_thr, 4) if not np.isnan(far1_thr) else "",
        "FAR_at_FAR1": round(far1_far, 4) if far1 else "",
        "FRR_at_FAR1": round(far1_frr, 4) if far1 else "",
        "ACC_at_EER": round(acc_eer, 4) if not np.isnan(acc_eer) else "",
    }

    # Console summary
    print("\n" + "=" * 72)
    print(f"ALGORITMA: {name}")
    print(f"Model: {model_path}")
    print(f"EER: {eer_val:.2f}% pada threshold {eer_thr:.2f}" if not np.isnan(eer_val) else "EER: n/a")
    if far1:
        print(f"Operasional (FAR<=1%): thr={far1_thr:.2f}, FAR={far1_far:.2f}%, FRR={far1_frr:.2f}%, GAR={100-far1_frr:.2f}%")
    else:
        print("Operasional (FAR<=1%): tidak ada threshold yang memenuhi; pakai FAR minimum.")
    print(f"ACC @EER: {acc_eer:.2f}%" if not np.isnan(acc_eer) else "ACC @EER: n/a")
    if not no_plot:
        print(f"Plot: {plot_path}")
    if not identity_df.empty:
        print(f"Per-identity report: {id_report_path}")
        print(identity_df.to_string(index=False))
    else:
        print("Per-identity report: tidak ada data genuine untuk dievaluasi.")

    return {"best": best_record, "sweep": sweep_df}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi model face recognition + threshold tuning.")
    parser.add_argument("--test-dir", type=Path, default=cfg.TEST_DIR)
    parser.add_argument("--impostor-dir", type=Path, default=cfg.IMPOSTOR_DIR)
    parser.add_argument("--no-plot", action="store_true", help="Lewati pembuatan plot PNG.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    ensure_directories()
    check_cv2_face()

    students = read_students()
    g_faces, g_labels, g_paths = load_labeled_faces(args.test_dir, "registered")
    i_faces, i_labels, i_paths = load_labeled_faces(args.impostor_dir, "impostor")

    if not g_faces and not i_faces:
        print("[eval] Error: tidak ada data uji di dataset/test/ maupun dataset/impostor/.")
        print("        Jalankan capture_dataset.py untuk subjek terdaftar dan --impostor.")
        raise SystemExit(1)

    all_faces = g_faces + i_faces
    all_labels = g_labels + i_labels
    all_paths = g_paths + i_paths

    print(f"[eval] Genuine samples: {len(g_faces)} | Impostor samples: {len(i_faces)}")
    if not i_faces:
        print("[eval] Peringatan: tidak ada impostor. FAR/EER tidak bermakna secara biometrik.")

    # Deteksi terpisah (laporan Stage 1)
    det = FaceDetector()
    det_rate = measure_detection_success_rate(all_paths, detector=det)
    print(f"[eval] Detection Success Rate: {det_rate['detection_rate_pct']:.2f}% "
          f"({int(det_rate['detected_images'])}/{int(det_rate['total_images'])})")

    best_records = []
    all_sweeps = []

    for spec in cfg.ALGORITHMS.values():
        result = evaluate_algorithm(spec, all_labels, all_faces, students, no_plot=args.no_plot)
        if result is None:
            continue
        best_records.append(result["best"])
        all_sweeps.append(result["sweep"])

    if all_sweeps:
        combined = pd.concat(all_sweeps, ignore_index=True)
        write_csv_table(cfg.THRESHOLD_SWEEP_CSV, combined.to_dict(orient="records"), cfg.THRESHOLD_SWEEP_HEADER)
        print(f"\n[eval] Threshold sweep tersimpan: {cfg.THRESHOLD_SWEEP_CSV}")

    if best_records:
        save_best_thresholds(best_records)
        print(f"[eval] Best thresholds tersimpan: {cfg.BEST_THRESHOLDS_CSV}")
        print(pd.DataFrame(best_records).to_string(index=False))
    else:
        print("[eval] Tidak ada model yang berhasil dievaluasi. Latih model dulu (train_models.py).")
        raise SystemExit(1)

    # Simpan ringkasan deteksi
    det_path = cfg.LOGS_DIR / "detection_report.csv"
    pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        **det_rate,
    }]).to_csv(det_path, index=False)
    print(f"[eval] Detection report: {det_path}")


if __name__ == "__main__":
    main()
