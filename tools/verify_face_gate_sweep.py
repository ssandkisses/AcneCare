"""
Sweep ambang kepercayaan MediaPipe Face Detection model SHORT-RANGE (model_selection=0).
Satu kali jalan pada conf=0.1, mencatat skor deteksi tertinggi tiap gambar, lalu tabel
ambang (0.3 .. 0.9) dihitung dari skor itu (hasilnya sama dengan menjalankan tiap ambang).

  python tools/verify_face_gate_sweep.py --test-dir "PATH/ACNE04_fixed/test" --nonface-dir "PATH/non_face"
Hasil per gambar: tools/face_gate_sweep.csv
"""
import argparse
import csv
import glob
import os

import cv2
import mediapipe as mp
import numpy as np

FOLDERS = ["mild", "moderate", "severe", "very_severe"]
EXTS = (".jpg", ".jpeg", ".png")
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def list_images(folder):
    return [p for p in sorted(glob.glob(os.path.join(folder, "*.*")))
            if p.lower().endswith(EXTS)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--nonface-dir", required=True)
    args = ap.parse_args()

    items = []
    for f in FOLDERS:
        items += [(p, f) for p in list_images(os.path.join(args.test_dir, f))]
    items += [(p, "NONFACE") for p in list_images(args.nonface_dir)]
    n_non = sum(1 for _, g in items if g == "NONFACE")
    if not items or n_non == 0:
        raise SystemExit("[!] Folder kosong. Cek --test-dir dan --nonface-dir.")
    print(f"ACNE04: {len(items) - n_non} gambar | non-wajah: {n_non} gambar")

    det = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.1)
    scores = {}
    for i, (p, g) in enumerate(items, 1):
        img = cv2.imread(p)
        s = 0.0
        if img is not None:
            res = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.detections:
                s = float(max(d.score[0] for d in res.detections))
        scores[p] = s
        if i % 25 == 0:
            print(f"  ... {i}/{len(items)}")

    groups = FOLDERS + ["NONFACE"]
    print("\n=== model_selection=0: PERSENTASE LOLOS per AMBANG ===")
    print(f"{'ambang':<8}" + "".join(f"{g:>13}" for g in groups) + f"{'ACNE04 total':>14}{'NONFACE n':>11}")
    for t in THRESHOLDS:
        row = f"{t:<8}"
        for g in groups:
            ps = [p for p, gr in items if gr == g]
            row += f"{100 * np.mean([scores[p] >= t for p in ps]):>12.1f}%"
        acne = [p for p, gr in items if gr != "NONFACE"]
        row += f"{100 * np.mean([scores[p] >= t for p in acne]):>13.1f}%"
        row += f"{sum(scores[p] >= t for p, gr in items if gr == 'NONFACE'):>8}/{n_non}"
        print(row)

    print("\nFoto NON-wajah dengan skor deteksi >= 0.1 (makin tinggi makin berbahaya):")
    for p, g in sorted(((p, g) for p, g in items if g == "NONFACE" and scores[p] >= 0.1),
                       key=lambda x: -scores[x[0]]):
        print(f"  {os.path.basename(p):<22} skor={scores[p]:.2f}")

    acne_sorted = sorted(((p, g) for p, g in items if g != "NONFACE"), key=lambda x: scores[x[0]])
    print("\n10 gambar ACNE04 dengan skor TERENDAH (kandidat yang ditolak):")
    for p, g in acne_sorted[:10]:
        print(f"  {os.path.basename(p):<22} {g:<12} skor={scores[p]:.2f}")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_gate_sweep.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "group", "max_score_ms0"])
        for p, g in items:
            w.writerow([os.path.basename(p), g, f"{scores[p]:.4f}"])
    print(f"\nHasil per gambar: {out}")


if __name__ == "__main__":
    main()
