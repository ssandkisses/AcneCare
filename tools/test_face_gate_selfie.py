"""
Uji gerbang wajah produksi (FaceDetector bawaan pipeline: model_selection=0, conf=0.5)
pada foto yang mewakili penggunaan nyata. Untuk Bab III 3.6.2 dan Bab IV 4.3.5.

Letakkan di acnecare/tools/test_face_gate_selfie.py. Jalankan dari root proyek:

  python tools\\test_face_gate_selfie.py --faces "C:\\data_tes\\selfie" --nonface "C:\\data_tes\\nonface"

--faces    folder berisi SUBFOLDER per kategori, misalnya:
              terang\\  redup\\  miring\\  kacamata\\  tertutup\\  buram\\
           (nama subfolder bebas; satu foto = satu file jpg/jpeg/png)
--nonface  (opsional) folder foto BUKAN wajah (tanpa subfolder)

Keluaran: persentase diterima per kategori + interval kepercayaan Wilson 95%,
dan tools/face_gate_selfie_results.csv (hasil per foto).
Foto wajah yang DITOLAK = salah tolak. Foto non-wajah yang DITERIMA = salah lolos.
Dengan n kecil, interval kepercayaannya lebar: tulis n dan intervalnya di skripsi.
"""
import argparse
import csv
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from app.ml.face_detection import FaceDetector  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def images_in(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(EXTS)]


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):5.1f}%  (CI95 {100 * lo:4.1f}-{100 * hi:4.1f}%)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", required=True)
    ap.add_argument("--nonface")
    args = ap.parse_args()

    det = FaceDetector(use_real_model=True)  # sama dengan pipeline (default)
    print(f"FaceDetector: model_selection={det.model_selection}, min_confidence={det.min_confidence}\n")

    rows = []
    print("=== FOTO WAJAH: persentase DITERIMA (makin tinggi makin baik) ===")
    total_k = total_n = 0
    for cat in sorted(os.listdir(args.faces)):
        cdir = os.path.join(args.faces, cat)
        if not os.path.isdir(cdir):
            continue
        paths = images_in(cdir)
        k = 0
        for p in paths:
            res = det.detect(p)
            ok = res.face_found
            k += ok
            rows.append(["wajah", cat, os.path.basename(p), int(ok), f"{res.confidence:.4f}"])
        total_k += k
        total_n += len(paths)
        print(f"{cat:<14} {fmt(k, len(paths))}")
    print(f"{'TOTAL':<14} {fmt(total_k, total_n)}\n")

    if args.nonface:
        paths = images_in(args.nonface)
        k = 0
        for p in paths:
            res = det.detect(p)
            ok = res.face_found
            k += ok
            rows.append(["nonwajah", "nonwajah", os.path.basename(p), int(ok), f"{res.confidence:.4f}"])
        print("=== FOTO NON-WAJAH: persentase SALAH LOLOS (makin rendah makin baik) ===")
        print(f"{'nonwajah':<14} {fmt(k, len(paths))}\n")

    out = os.path.join(ROOT, "tools", "face_gate_selfie_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["jenis", "kategori", "file", "diterima", "skor_deteksi"])
        w.writerows(rows)
    print("Hasil per foto:", out)


if __name__ == "__main__":
    main()
