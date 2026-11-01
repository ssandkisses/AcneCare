"""
Ukur berapa banyak gambar yang LOLOS gerbang wajah untuk beberapa konfigurasi detektor,
supaya keputusan "ganti/longgarkan detektor atau tidak" berdasarkan data, bukan tebakan.

Jalankan dari root project (venv aktif):
  python tools/verify_face_gate.py --test-dir "PATH/ACNE04_fixed/test"
  python tools/verify_face_gate.py --test-dir "..." --nonface-dir "PATH/folder_foto_non_wajah"

--test-dir     : folder test ACNE04 (subfolder mild/moderate/severe/very_severe)
--nonface-dir  : (opsional tapi disarankan) 20-30 foto BUKAN wajah: pemandangan, benda,
                 tangan, hewan, dokumen. Dipakai untuk mengukur "salah lolos".
Hasil per gambar juga disimpan ke tools/face_gate_results.csv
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
MAX_SIDE = 800  # untuk Haar (hemat waktu)


class MPDetector:
    def __init__(self, model_selection: int, conf: float):
        self.d = mp.solutions.face_detection.FaceDetection(
            model_selection=model_selection, min_detection_confidence=conf)

    def __call__(self, bgr) -> bool:
        res = self.d.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return bool(res.detections)


class HaarDetector:
    """Wajah frontal + profil (profil dicoba juga pada gambar yang di-flip)."""
    def __init__(self):
        base = cv2.data.haarcascades
        self.front = cv2.CascadeClassifier(os.path.join(base, "haarcascade_frontalface_default.xml"))
        self.prof = cv2.CascadeClassifier(os.path.join(base, "haarcascade_profileface.xml"))

    def __call__(self, bgr) -> bool:
        h, w = bgr.shape[:2]
        s = MAX_SIDE / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        min_size = (max(40, gray.shape[1] // 10),) * 2
        if len(self.front.detectMultiScale(gray, 1.1, 4, minSize=min_size)) > 0:
            return True
        for g in (gray, cv2.flip(gray, 1)):
            if len(self.prof.detectMultiScale(g, 1.1, 4, minSize=min_size)) > 0:
                return True
        return False


def build_variants():
    mp_now = MPDetector(1, 0.5)
    mp_03 = MPDetector(1, 0.3)
    haar = HaarDetector()
    return {
        "A. MediaPipe ms=1 conf=0.5 (KODE SEKARANG)": mp_now,
        "B. MediaPipe ms=1 conf=0.3": mp_03,
        "C. MediaPipe ms=1 conf=0.2": MPDetector(1, 0.2),
        "D. MediaPipe ms=0 conf=0.3": MPDetector(0, 0.3),
        "E. Haar frontal+profil": haar,
        "F. GABUNGAN: B atau E": lambda img: mp_03(img) or haar(img),
    }


def list_images(folder):
    return [p for p in sorted(glob.glob(os.path.join(folder, "*.*")))
            if p.lower().endswith(EXTS)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--nonface-dir")
    args = ap.parse_args()

    items = []  # (path, group)
    for f in FOLDERS:
        items += [(p, f) for p in list_images(os.path.join(args.test_dir, f))]
    if not items:
        raise SystemExit(f"[!] Tidak ada gambar di {args.test_dir}")
    nonface = list_images(args.nonface_dir) if args.nonface_dir else []
    if args.nonface_dir and not nonface:
        raise SystemExit(f"[!] Tidak ada gambar di {args.nonface_dir}")
    items += [(p, "NONFACE") for p in nonface]
    print(f"ACNE04 test: {len(items) - len(nonface)} gambar | non-wajah: {len(nonface)} gambar\n")

    variants = build_variants()
    results = {v: {} for v in variants}  # variant -> path -> bool
    for n, (path, group) in enumerate(items, 1):
        img = cv2.imread(path)
        for v, det in variants.items():
            results[v][path] = False if img is None else bool(det(img))
        if n % 25 == 0:
            print(f"  ... {n}/{len(items)}")

    groups = FOLDERS + (["NONFACE"] if nonface else [])
    print("\n=== PERSENTASE GAMBAR YANG LOLOS GERBANG ===")
    header = f"{'konfigurasi':<46}" + "".join(f"{g:>13}" for g in groups) + f"{'ACNE04 total':>14}"
    print(header)
    for v in variants:
        row = f"{v:<46}"
        for g in groups:
            ps = [p for p, gr in items if gr == g]
            row += f"{100 * np.mean([results[v][p] for p in ps]):>12.1f}%"
        acne = [p for p, gr in items if gr != "NONFACE"]
        row += f"{100 * np.mean([results[v][p] for p in acne]):>13.1f}%"
        print(row)
    if nonface:
        print("\nKolom NONFACE = persentase foto BUKAN wajah yang salah lolos (makin kecil makin baik).")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_gate_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "group"] + list(variants))
        for p, g in items:
            w.writerow([os.path.basename(p), g] + [int(results[v][p]) for v in variants])
    print(f"\nHasil per gambar: {out}")


if __name__ == "__main__":
    main()
