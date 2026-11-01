"""
Diagnostik v2: apakah jerawat memengaruhi prediksi jenis kulit?

Untuk tiap foto, model skin type (jalur produksi) dijalankan pada empat versi:
  penuh        = seluruh foto
  penuh+tutup  = seluruh foto, kotak lesi YOLO ditutup dengan cv2.inpaint
  wajah        = crop kotak wajah MediaPipe + margin 15%
  wajah+tutup  = crop wajah dari foto yang lesinya sudah ditutup
Semua versi memakai pembacaan gambar PIL + resize LANCZOS 224 supaya perbandingannya adil
("penuh" setara jalur web, selisih hanya noise decoder).

Struktur folder yang disarankan (jenis kulit = pengakuan orang di foto, dengan izin mereka):
  kontrol\\mulus\\dry\\*.jpg     kontrol\\mulus\\oily\\*.jpg
  kontrol\\jerawat\\dry\\*.jpg   kontrol\\jerawat\\oily\\*.jpg
Folder tanpa subfolder dry/oily dibaca sebagai foto tanpa label (hanya dihitung P(Oily)-nya).

Letakkan di acnecare/tools/diag_skin_type_inpaint.py. Jalankan dari root proyek:
  python tools\\diag_skin_type_inpaint.py --dir "C:\\...\\kontrol"

Pratinjau foto yang sudah ditutup disimpan di tools/diag_inpaint_preview/ -- LIHAT dulu apakah
kotak jatuh tepat di lesi. Skrip ini hanya mengukur. Jangan memilih versi hanya karena
menghasilkan lebih banyak Oily; pilihan harus divalidasi pada foto berlabel.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import mediapipe as mp  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from app.ml.pipeline import YOLO_CONF, YOLO_IOU, YOLO_WEIGHTS_PATH  # noqa: E402
from app.ml.skin_type_model import SkinTypeModel  # noqa: E402
from app.ml.yolo_model import LesionCounter  # noqa: E402
from config import Config  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")
VARIANTS = ["penuh", "penuh+tutup", "wajah", "wajah+tutup"]

model = SkinTypeModel(use_real_model=True, weights_dir=Config.SKIN_TYPE_WEIGHTS_DIR)
face_det = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
yolo = LesionCounter(YOLO_WEIGHTS_PATH, conf=YOLO_CONF, iou=YOLO_IOU)


def p_oily(img):
    arr = np.asarray(img.convert("RGB").resize((224, 224), Image.LANCZOS), dtype="float32")
    return float(model.predict(arr)["probabilities"]["Oily"])


def inpaint(img, boxes):
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for x1, y1, x2, y2 in boxes:
        if x2 <= x1 or y2 <= y1:
            continue
        pad = int(0.15 * max(x2 - x1, y2 - y1)) + 2
        cv2.rectangle(mask, (max(0, x1 - pad), max(0, y1 - pad)),
                      (min(W - 1, x2 + pad), min(H - 1, y2 + pad)), 255, -1)
    out = cv2.inpaint(bgr, mask, 5, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def crop_face(img):
    res = face_det.process(np.asarray(img.convert("RGB")))
    if not res.detections:
        return None, None
    d = max(res.detections, key=lambda x: x.score[0])
    b = d.location_data.relative_bounding_box
    W, H = img.size
    x, y, w, h = b.xmin * W, b.ymin * H, b.width * W, b.height * H
    return (int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))), None


def crop_box(img, box, m=0.15):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    W, H = img.size
    return img.crop((int(max(0, x1 - m * w)), int(max(0, y1 - m * h)),
                     int(min(W, x2 + m * w)), int(min(H, y2 + m * h))))


def walk(folder):
    for dp, _, fs in os.walk(folder):
        for f in sorted(fs):
            if f.lower().endswith(EXTS):
                yield os.path.relpath(dp, folder), os.path.join(dp, f)


def split_group(rel):
    parts = [] if rel == "." else rel.split(os.sep)
    if parts and parts[-1].lower() in ("dry", "oily"):
        return (os.sep.join(parts[:-1]) or "(root)"), parts[-1].lower()
    return (rel if rel != "." else "(root)"), None


def cell(vals):
    v = np.array([x for x in vals if not np.isnan(x)], dtype=float)
    return f"{v.mean():.2f} ({(v >= 0.5).sum()}/{len(v)})" if len(v) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    prev = os.path.join(ROOT, "tools", "diag_inpaint_preview")
    os.makedirs(prev, exist_ok=True)

    rows = []
    for rel, path in walk(args.dir):
        group, label = split_group(rel)
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        boxes = [list(map(int, b)) for b in yolo.detect(path)]
        img_t = inpaint(img, boxes) if boxes else img

        pv = {"penuh": p_oily(img), "penuh+tutup": p_oily(img_t)}
        fb, _ = crop_face(img)
        if fb is not None:
            pv["wajah"] = p_oily(crop_box(img, fb))
            pv["wajah+tutup"] = p_oily(crop_box(img_t, fb))
        else:
            pv["wajah"] = pv["wajah+tutup"] = float("nan")

        pr = img_t.copy()
        pr.thumbnail((900, 900))
        pr.save(os.path.join(prev, f"{group.replace(os.sep, '_')}_{os.path.splitext(os.path.basename(path))[0]}_tutup.jpg"))
        rows.append({"group": group, "label": label, "file": os.path.basename(path), "n_lesi": len(boxes), "p": pv})

    groups = sorted({r["group"] for r in rows})
    print("\n=== P(Oily): rata-rata (jumlah >= 0.5 / n foto) ===")
    print(f"{'kelompok':<22}{'n':>4}{'lesi':>6}" + "".join(f"{v:>16}" for v in VARIANTS))
    for g in groups + ["TOTAL"]:
        rs = [r for r in rows if g == "TOTAL" or r["group"] == g]
        print(f"{g:<22}{len(rs):>4}{np.mean([r['n_lesi'] for r in rs]):>6.1f}"
              + "".join(f"{cell([r['p'][v] for r in rs]):>16}" for v in VARIANTS))

    print("\n=== Dampak penutupan lesi (versi penuh): selisih P(Oily) = penuh+tutup - penuh ===")
    for g in groups + ["TOTAL"]:
        rs = [r for r in rows if (g == "TOTAL" or r["group"] == g) and r["n_lesi"] > 0]
        if not rs:
            print(f"{g:<22} (tidak ada foto dengan lesi terdeteksi)")
            continue
        d = np.array([r["p"]["penuh+tutup"] - r["p"]["penuh"] for r in rs])
        flip = sum(r["p"]["penuh"] < 0.5 <= r["p"]["penuh+tutup"] for r in rs)
        print(f"{g:<22} n={len(rs):<3} rata-rata selisih {d.mean():+.3f} | naik {(d > 0).sum()}, turun {(d < 0).sum()} | berubah ke Oily: {flip}")

    lab = [r for r in rows if r["label"]]
    if lab:
        print("\n=== AKURASI pada foto berlabel (jenis kulit menurut pengakuan; n kecil, baca dengan hati-hati) ===")
        print(f"{'kelompok':<22}{'n':>4}" + "".join(f"{v:>14}" for v in VARIANTS))
        for g in sorted({r["group"] for r in lab}) + ["TOTAL"]:
            rs = [r for r in lab if g == "TOTAL" or r["group"] == g]
            out = ""
            for v in VARIANTS:
                ok = [(r["p"][v] >= 0.5) == (r["label"] == "oily") for r in rs if not np.isnan(r["p"][v])]
                out += f"{sum(ok)}/{len(ok)}".rjust(14)
            print(f"{g:<22}{len(rs):>4}{out}")

    out = os.path.join(ROOT, "tools", "diag_skin_type_inpaint.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kelompok", "label", "file", "n_lesi"] + [f"p_oily_{v}" for v in VARIANTS])
        for r in rows:
            w.writerow([r["group"], r["label"] or "", r["file"], r["n_lesi"]] + [f"{r['p'][v]:.4f}" for v in VARIANTS])
    print("\nHasil per foto:", out)
    print("Pratinjau foto dengan lesi ditutup:", prev)


if __name__ == "__main__":
    main()
