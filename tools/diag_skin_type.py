"""
Diagnostik: kenapa jenis kulit di web hampir selalu "Dry"?

Mengukur P(Oily) model skin type (jalur produksi) pada tiga versi tiap foto:
  penuh  = seluruh foto, persis seperti yang dikirim web ke model
  wajah  = crop kotak wajah dari MediaPipe + margin 15%
  tengah = bagian tengah kotak wajah (pipi/dahi/hidung, 60% lebar x 70% tinggi)
dan, bila --ref diberikan, P(Oily) pada gambar uji dari dataset latih (sebagai pembanding
"dalam distribusi"). Skrip ini hanya mengukur; jangan memilih versi crop hanya karena
menghasilkan lebih banyak Oily. Pilihan harus divalidasi pada foto berlabel jenis kulit.

Letakkan di acnecare/tools/diag_skin_type.py. Jalankan dari root proyek:

  python tools\\diag_skin_type.py --dir "C:\\...\\dataset\\buat_test" --ref "C:\\data_tes\\Jenis_Kulit2_Ready\\test"

--dir  folder foto (boleh bersubfolder; dibaca rekursif)
--ref  (opsional) folder test dataset skin type dengan subfolder dry\\ dan oily\\ (file source_*)
Hasil per foto: tools/diag_skin_type.csv
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import mediapipe as mp  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from app.ml.preprocessing import load_and_preprocess  # noqa: E402
from app.ml.skin_type_model import SkinTypeModel  # noqa: E402
from config import Config  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")

model = SkinTypeModel(use_real_model=True, weights_dir=Config.SKIN_TYPE_WEIGHTS_DIR)
detector = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)


def p_oily(arr):
    return float(model.predict(arr)["probabilities"]["Oily"])


def pil_to_arr(img):
    return np.asarray(img.convert("RGB").resize((224, 224), Image.LANCZOS), dtype="float32")


def face_box(img):
    res = detector.process(np.asarray(img.convert("RGB")))
    if not res.detections:
        return None
    d = max(res.detections, key=lambda x: x.score[0])
    b = d.location_data.relative_bounding_box
    return b.xmin, b.ymin, b.width, b.height


def crops(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    box = face_box(img)
    if box is None:
        return None, None
    W, H = img.size
    x, y, w, h = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    m = 0.15
    face = img.crop((int(max(0, x - m * w)), int(max(0, y - m * h)),
                     int(min(W, x + w + m * w)), int(min(H, y + h + m * h))))
    mid = img.crop((int(max(0, x + 0.20 * w)), int(max(0, y + 0.15 * h)),
                    int(min(W, x + 0.80 * w)), int(min(H, y + 0.85 * h))))
    return pil_to_arr(face), pil_to_arr(mid)


def walk(folder):
    for dp, _, fs in os.walk(folder):
        for f in sorted(fs):
            if f.lower().endswith(EXTS):
                yield os.path.relpath(dp, folder), os.path.join(dp, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref")
    args = ap.parse_args()

    if args.ref:
        print("=== PEMBANDING (gambar uji dataset latih, jalur produksi) ===")
        for cls in ("dry", "oily"):
            cdir = os.path.join(args.ref, cls)
            ps = [p for f in sorted(os.listdir(cdir)) if f.lower().startswith("source_")
                  for p in [os.path.join(cdir, f)]]
            v = np.array([p_oily(load_and_preprocess(p)) for p in ps])
            print(f"{cls:<5} n={len(v):<3} rata-rata P(Oily)={v.mean():.2f}  diprediksi Oily: {(v >= 0.5).sum()}/{len(v)}")
        print()

    rows = []
    for cat, p in walk(args.dir):
        pf = p_oily(load_and_preprocess(p))
        face, mid = crops(p)
        pw = p_oily(face) if face is not None else float("nan")
        pm = p_oily(mid) if mid is not None else float("nan")
        rows.append([cat, os.path.basename(p), pf, pw, pm])

    cats = sorted({r[0] for r in rows})
    print("=== FOTO WEB: P(Oily) rata-rata dan jumlah diprediksi Oily (P>=0.5) ===")
    print(f"{'kategori':<14}{'n':>4}  {'penuh':>18}  {'wajah':>18}  {'tengah':>18}")
    for c in cats + ["TOTAL"]:
        rs = [r for r in rows if c == "TOTAL" or r[0] == c]
        cells = []
        for j in (2, 3, 4):
            v = np.array([r[j] for r in rs], dtype=float)
            v = v[~np.isnan(v)]
            cells.append(f"{v.mean():.2f} ({(v >= 0.5).sum()}/{len(v)})" if len(v) else "-")
        print(f"{c:<14}{len(rs):>4}  {cells[0]:>18}  {cells[1]:>18}  {cells[2]:>18}")
    print("\nFormat sel: rata-rata P(Oily) (jumlah Oily/jumlah foto yang bisa dihitung).")

    out = os.path.join(ROOT, "tools", "diag_skin_type.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kategori", "file", "p_oily_penuh", "p_oily_wajah", "p_oily_tengah"])
        for r in rows:
            w.writerow([r[0], r[1]] + [f"{x:.4f}" for x in r[2:]])
    print("Hasil per foto:", out)


if __name__ == "__main__":
    main()
