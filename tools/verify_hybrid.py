"""
Verifikasi END-TO-END hybrid (EfficientNetB0 ensemble + YOLO safety net) memakai
kelas yang sama persis dengan aplikasi web (SeverityModel, LesionCounter, apply_safety_net).

Jalankan dari root project (venv aktif):
  python tools/verify_hybrid.py --test-dir "PATH/ACNE04_fixed/test"

Ekspektasi (notebook, YOLO clean, conf 0.125): CNN murni ~79.45%, hybrid ~81.51%.
Selisih +-1 gambar wajar (beda decoder JPEG PIL vs TF).
"""
import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app", "ml"))  # import langsung, tanpa memicu app/__init__

from hybrid import apply_safety_net          # noqa: E402
from severity_model import SeverityModel     # noqa: E402
from yolo_model import LesionCounter         # noqa: E402

FOLDERS = ["mild", "moderate", "severe", "very_severe"]
LABELS = ["Ringan", "Sedang", "Parah", "Sangat Parah"]  # urutan sama dengan FOLDERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--weights-dir", default=os.path.join(ROOT, "app", "ml", "weights", "severity"))
    ap.add_argument("--yolo", default=os.path.join(ROOT, "app", "ml", "weights", "yolo", "best.pt"))
    args = ap.parse_args()

    items = []  # (path, indeks kelas asli)
    for i, folder in enumerate(FOLDERS):
        for p in sorted(glob.glob(os.path.join(args.test_dir, folder, "*.*"))):
            items.append((p, i))
    print(f"Gambar test: {len(items)}  (ekspektasi 146)")
    if not items:
        raise SystemExit("[!] Tidak ada gambar. Cek --test-dir.")
    if not os.path.exists(args.yolo):
        raise SystemExit(f"[!] best.pt tidak ditemukan di {args.yolo}")

    sev = SeverityModel(use_real_model=True, weights_dir=args.weights_dir, seeds=[42, 123, 2026])
    yolo = LesionCounter(args.yolo, conf=0.125, iou=0.50)

    y_true, y_cnn, y_hyb, rows = [], [], [], []
    for n, (path, true_idx) in enumerate(items, 1):
        cnn = sev.predict_from_path(path)
        count = len(yolo.detect(path))
        hyb = apply_safety_net(cnn, count)
        y_true.append(true_idx)
        y_cnn.append(LABELS.index(cnn["label"]))
        y_hyb.append(LABELS.index(hyb["label"]))
        if hyb["corrected_by_yolo"]:
            rows.append((os.path.basename(path), FOLDERS[true_idx], cnn["label"], count,
                         hyb["label"], hyb["label"] == LABELS[true_idx]))
        if n % 20 == 0:
            print(f"  ... {n}/{len(items)}")

    y_true, y_cnn, y_hyb = map(np.array, (y_true, y_cnn, y_hyb))

    def report(name, y_pred):
        acc = (y_pred == y_true).mean()
        print(f"\n=== {name}: akurasi {acc*100:.2f}% ({int((y_pred == y_true).sum())}/{len(y_true)}) ===")
        for i, f in enumerate(FOLDERS):
            m = y_true == i
            tp = int(((y_pred == i) & m).sum())
            pred_i = int((y_pred == i).sum())
            rec = tp / m.sum() if m.sum() else 0
            prec = tp / pred_i if pred_i else 0
            print(f"  {f:<12} n={int(m.sum()):<3} recall={rec*100:5.1f}%  precision={prec*100:5.1f}%")

    report("CNN murni (EfficientNetB0 ensemble)", y_cnn)
    report("HYBRID (CNN + YOLO safety net)", y_hyb)

    print(f"\nGambar yang dikoreksi YOLO: {len(rows)}")
    benar = sum(r[5] for r in rows)
    print(f"  koreksi benar (cocok ground truth): {benar} | koreksi salah: {len(rows) - benar}")
    for r in rows:
        print(f"  {r[0]:<18} asli={r[1]:<12} CNN={r[2]:<13} lesi={r[3]:<3} -> {r[4]:<13} {'OK' if r[5] else 'SALAH'}")


if __name__ == "__main__":
    main()
