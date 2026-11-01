"""
Diagnostik v3: jenis kulit dari patch pipi yang bebas lesi.

Tiga kandidat (ditetapkan di muka, jangan ditambah setelah melihat hasil):
  penuh = seluruh foto (jalur web sekarang)
  wajah = crop kotak wajah MediaPipe + margin 15%
  patch = rata-rata P(Oily) dari patch pipi kiri/kanan yang TIDAK menyentuh kotak lesi YOLO
Posisi patch dihitung dari titik mata dan mulut MediaPipe: turun 55% jarak mata-mulut dari tiap mata
(hanya komponen tegak lurus garis mata, supaya patch tidak tertarik ke hidung), digeser keluar 0,15 x jarak
antar-mata; sisi patch = 0,50 x jarak antar-mata. Patch tidak valid bila keluar gambar, pusatnya di luar
kotak wajah, atau bersinggungan dengan kotak lesi (margin 15%).

Struktur folder (jenis kulit = pengakuan / uji kertas minyak; relawan normal/kombinasi jangan dimasukkan):
  kontrol\\mulus\\dry\\orang01_foto1.jpg     kontrol\\mulus\\oily\\orang02_foto1.jpg
  kontrol\\jerawat\\dry\\...                 kontrol\\jerawat\\oily\\...
ID orang = bagian nama file sebelum "_" pertama (tanpa "_" = seluruh nama file). Akurasi dihitung
per ORANG (rata-rata P(Oily) semua fotonya), karena foto dari orang yang sama tidak independen.

Jalankan dari root proyek:
  python tools\\diag_skin_type_patch.py --dir "C:\\...\\kontrol"

Pratinjau (patch hijau = valid, merah = tidak valid, kuning = kotak lesi) disimpan di
tools/diag_patch_preview/ -- LIHAT dulu apakah patch jatuh di pipi. Skrip ini hanya mengukur.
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
VARIANTS = ["penuh", "wajah", "patch"]

model = SkinTypeModel(use_real_model=True, weights_dir=Config.SKIN_TYPE_WEIGHTS_DIR)
face_det = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
yolo = LesionCounter(YOLO_WEIGHTS_PATH, conf=YOLO_CONF, iou=YOLO_IOU)


def p_oily(img):
    arr = np.asarray(img.convert("RGB").resize((224, 224), Image.LANCZOS), dtype="float32")
    return float(model.predict(arr)["probabilities"]["Oily"])


def detect_face(img):
    res = face_det.process(np.asarray(img.convert("RGB")))
    if not res.detections:
        return None, None
    d = max(res.detections, key=lambda x: x.score[0])
    W, H = img.size
    b = d.location_data.relative_bounding_box
    bbox = (b.xmin * W, b.ymin * H, (b.xmin + b.width) * W, (b.ymin + b.height) * H)
    pts = [(k.x * W, k.y * H) for k in d.location_data.relative_keypoints]
    return bbox, pts


def crop_face(img, bbox, m=0.15):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    W, H = img.size
    return img.crop((int(max(0, x1 - m * w)), int(max(0, y1 - m * h)), int(min(W, x2 + m * w)), int(min(H, y2 + m * h))))


def cheek_patches(pts):
    """pts: [mata, mata, hidung, mulut, telinga, telinga] dalam piksel. Mengembalikan 2 kotak patch."""
    a, b, m = np.array(pts[0]), np.array(pts[1]), np.array(pts[3])
    d = np.linalg.norm(a - b)
    v = (a - b) / d                      # sumbu garis mata
    c = (a + b) / 2                      # titik tengah antar-mata
    down = (m - c) - np.dot(m - c, v) * v  # komponen "ke bawah" saja (tegak lurus garis mata)
    h = np.linalg.norm(down)
    n = down / h
    boxes = []
    for e in (a, b):
        out = (e - c) / np.linalg.norm(e - c)             # arah keluar (menjauhi hidung)
        ctr = e + 0.55 * h * n + 0.15 * d * out           # turun 55% jarak mata-mulut, geser keluar
        s = 0.50 * d
        boxes.append((ctr[0] - s / 2, ctr[1] - s / 2, ctr[0] + s / 2, ctr[1] + s / 2))
    return boxes


def patch_valid(box, W, H, lesions, bbox):
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
        return False
    bx1, by1, bx2, by2 = bbox  # pusat patch harus di dalam kotak wajah (toleransi 5%)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    mw, mh = 0.05 * (bx2 - bx1), 0.05 * (by2 - by1)
    if not (bx1 - mw <= cx <= bx2 + mw and by1 - mh <= cy <= by2 + mh):
        return False
    for lx1, ly1, lx2, ly2 in lesions:
        pad = 0.15 * max(lx2 - lx1, ly2 - ly1)
        if not (x2 < lx1 - pad or x1 > lx2 + pad or y2 < ly1 - pad or y1 > ly2 + pad):
            return False
    return True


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


CFG = {"person": "first"}


def person_id(fname):
    stem = os.path.splitext(fname)[0]
    if "_" not in stem:
        return stem
    return stem.split("_")[-1] if CFG["person"] == "last" else stem.split("_")[0]


def cell(vals):
    v = np.array([x for x in vals if not np.isnan(x)], dtype=float)
    return f"{v.mean():.2f} ({(v >= 0.5).sum()}/{len(v)})" if len(v) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--person", choices=["first", "last"], default="first",
                    help="ID orang = token PERTAMA (orang01_foto1.jpg) atau TERAKHIR (jerawat_jerawat_o1.jpg) nama file")
    args = ap.parse_args()
    CFG["person"] = args.person
    prev = os.path.join(ROOT, "tools", "diag_patch_preview")
    os.makedirs(prev, exist_ok=True)

    rows = []
    for rel, path in walk(args.dir):
        group, label = split_group(rel)
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        W, H = img.size
        lesions = [list(map(int, b)) for b in yolo.detect(path)]
        p = {"penuh": p_oily(img), "wajah": float("nan"), "patch": float("nan")}
        n_valid, side = 0, 0
        bbox, pts = detect_face(img)
        vis = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        for lx1, ly1, lx2, ly2 in lesions:
            cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)
        if bbox is not None:
            p["wajah"] = p_oily(crop_face(img, bbox))
            ps = []
            for box in cheek_patches(pts):
                ok = patch_valid(box, W, H, lesions, bbox)
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0) if ok else (0, 0, 255), 3)
                if ok:
                    ps.append(p_oily(img.crop((x1, y1, x2, y2))))
                    side = x2 - x1
            n_valid = len(ps)
            if ps:
                p["patch"] = float(np.mean(ps))
        small = cv2.resize(vis, None, fx=min(1.0, 900 / max(W, H)), fy=min(1.0, 900 / max(W, H)))
        cv2.imwrite(os.path.join(prev, f"{group.replace(os.sep, '_')}_{os.path.splitext(os.path.basename(path))[0]}_patch.jpg"), small)
        rows.append({"group": group, "label": label, "file": os.path.basename(path), "person": person_id(os.path.basename(path)),
                     "n_lesi": len(lesions), "n_patch": n_valid, "side": side, "p": p})

    groups = sorted({r["group"] for r in rows})
    print("\n=== FOTO: P(Oily) rata-rata (jumlah >= 0.5 / n foto yang bisa dihitung) ===")
    print(f"{'kelompok':<22}{'foto':>5}{'orang':>6}{'patch valid':>12}" + "".join(f"{v:>16}" for v in VARIANTS))
    for g in groups + ["TOTAL"]:
        rs = [r for r in rows if g == "TOTAL" or r["group"] == g]
        print(f"{g:<22}{len(rs):>5}{len({r['person'] for r in rs}):>6}{sum(r['n_patch'] > 0 for r in rs):>12}"
              + "".join(f"{cell([r['p'][v] for r in rs]):>16}" for v in VARIANTS))
    small_patch = [r for r in rows if 0 < r["side"] < 112]
    if small_patch:
        print(f"\nCATATAN: {len(small_patch)} foto punya patch < 112 px (diperbesar > 2x ke 224) -> resolusi foto rendah.")

    lab = [r for r in rows if r["label"]]
    if lab:
        print("\n=== AKURASI PER ORANG (rata-rata P(Oily) semua foto orang itu; n kecil, baca hati-hati) ===")
        print(f"{'kelompok':<22}{'orang':>6}" + "".join(f"{v:>12}" for v in VARIANTS))
        keys = sorted({(r["group"], r["label"], r["person"]) for r in lab})
        for g in sorted({k[0] for k in keys}) + ["TOTAL"]:
            ks = [k for k in keys if g == "TOTAL" or k[0] == g]
            out = ""
            for v in VARIANTS:
                ok = []
                for (gg, lb, pe) in ks:
                    vals = [r["p"][v] for r in lab if (r["group"], r["label"], r["person"]) == (gg, lb, pe)]
                    vals = [x for x in vals if not np.isnan(x)]
                    if vals:
                        ok.append((np.mean(vals) >= 0.5) == (lb == "oily"))
                out += f"{sum(ok)}/{len(ok)}".rjust(12)
            print(f"{g:<22}{len(ks):>6}{out}")

    if lab:
        # Tingkat ORANG: rata-rata P(Oily) semua foto orang itu, lalu per kelas (akurasi saja menyesatkan bila label timpang)
        ppl = {}
        for r in lab:
            ppl.setdefault((r["label"], r["person"]), []).append(r)
        n_dry = sum(1 for k in ppl if k[0] == "dry")
        n_oily = sum(1 for k in ppl if k[0] == "oily")
        print(f"\n=== RECALL PER KELAS & BALANCED ACCURACY (tingkat orang: {n_dry} dry, {n_oily} oily) ===")
        print(f"{'versi':<10}{'recall Dry':>14}{'recall Oily':>14}{'balanced acc':>16}")
        for v in VARIANTS:
            hit = {"dry": [0, 0], "oily": [0, 0]}
            for (lb, pe), rs in ppl.items():
                vals = [r["p"][v] for r in rs if not np.isnan(r["p"][v])]
                if not vals:
                    continue
                hit[lb][1] += 1
                hit[lb][0] += (np.mean(vals) >= 0.5) == (lb == "oily")
            rec = {k: (h[0] / h[1] if h[1] else float("nan")) for k, h in hit.items()}
            bal = np.nanmean([rec["dry"], rec["oily"]])
            print(f"{v:<10}{hit['dry'][0]}/{hit['dry'][1]:>3} = {rec['dry']:.2f}{hit['oily'][0]:>6}/{hit['oily'][1]:<3}= {rec['oily']:.2f}{bal:>12.2f}")
        tot = n_dry + n_oily
        if tot:
            print(f"Pembanding 'selalu Oily': akurasi {n_oily}/{tot} = {n_oily / tot:.2f}, balanced accuracy 0.50")
            print("Versi yang tidak mengalahkan pembanding ini pada balanced accuracy belum terbukti membedakan kedua kelas.")

    out = os.path.join(ROOT, "tools", "diag_skin_type_patch.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kelompok", "label", "orang", "file", "n_lesi", "patch_valid", "sisi_patch_px"] + [f"p_oily_{v}" for v in VARIANTS])
        for r in rows:
            w.writerow([r["group"], r["label"] or "", r["person"], r["file"], r["n_lesi"], r["n_patch"], r["side"]]
                       + [f"{r['p'][v]:.4f}" for v in VARIANTS])
    print("\nHasil per foto:", out)
    print("Pratinjau patch:", prev)


if __name__ == "__main__":
    main()