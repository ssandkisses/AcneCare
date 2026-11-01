"""
Cek apakah preprocessing jalur SKIN TYPE di web cocok dengan cara dataset Dry/Oily dibuat.

Dataset dibuat oleh prepare_skin_type_dataset.py:
    exif_transpose -> convert RGB -> resize 224x224 LANCZOS -> simpan JPEG (quality 95)
Web (preprocessing.py) memakai: convert RGB -> resize((224,224)) (default PIL = BICUBIC), tanpa exif_transpose.

Test split sudah berukuran 224x224, jadi untuk mengukur dampak resize skrip ini memakai
GAMBAR ASLI (folder source) dari file test yang sama:

  python tools/verify_skin_type.py ^
     --processed-test "C:\\...\\skin type\\Jenis Kulit2_clean_split\\test" ^
     --source "C:\\...\\skin type\\Jenis Kulit2"

Jalankan dari root project (venv aktif). Memakai kelas SkinTypeModel yang sama dengan web.
"""
import argparse
import io
import os
import re
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app", "ml"))
from skin_type_model import SkinTypeModel  # noqa: E402

CLASSES = ["Dry", "Oily"]
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SIZE = (224, 224)


def arr(img):
    return np.asarray(img.convert("RGB"), dtype="float32")


def v_training(proc_path, orig_path):      # persis yang dilihat model saat training/test
    with Image.open(proc_path) as im:
        return arr(im)


def v_web_now(proc_path, orig_path):       # preprocessing.py sekarang
    with Image.open(orig_path) as im:
        return arr(im.convert("RGB").resize(SIZE))


def v_lanczos_exif(proc_path, orig_path):  # cara dataset dibuat (tanpa kompresi JPEG)
    with Image.open(orig_path) as im:
        return arr(ImageOps.exif_transpose(im.convert("RGB")).resize(SIZE, Image.LANCZOS))


def v_lanczos_exif_jpeg(proc_path, orig_path):  # + JPEG q95 seperti saat dataset disimpan
    with Image.open(orig_path) as im:
        im = ImageOps.exif_transpose(im.convert("RGB")).resize(SIZE, Image.LANCZOS)
    if proc_path.lower().endswith((".jpg", ".jpeg")):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95)
        buf.seek(0)
        im = Image.open(buf)
    return arr(im)


VARIANTS = {
    "training_asli": v_training,
    "web_sekarang (bicubic, tanpa EXIF)": v_web_now,
    "lanczos+EXIF (cara dataset)": v_lanczos_exif,
    "lanczos+EXIF+JPEG95 (tiruan penuh)": v_lanczos_exif_jpeg,
}


def find_subdir(parent, name):
    """Cari subfolder `name` di `parent` tanpa peduli huruf besar/kecil. None kalau tidak ada."""
    if not os.path.isdir(parent):
        return None
    for d in os.listdir(parent):
        if d.lower() == name.lower() and os.path.isdir(os.path.join(parent, d)):
            return os.path.join(parent, d)
    return None


def peek(path, n=15):
    return sorted(os.listdir(path))[:n] if os.path.isdir(path) else "(folder tidak ada)"


def detect_seeds(wdir):
    seeds = sorted({int(m.group(1)) for f in os.listdir(wdir) for m in [re.search(r"seed(\d+)", f)] if m})
    return seeds or [42, 123, 2024]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-test", required=True)
    ap.add_argument("--source", default=None,
                    help="(opsional) folder gambar ASLI. Tanpa ini hanya varian training_asli yang dijalankan.")
    ap.add_argument("--weights-dir", default=os.path.join(ROOT, "app", "ml", "weights", "skin_type"))
    ap.add_argument("--seeds", default=None,
                    help="seed yang dipakai web, mis. 2024 atau 42,123,2024. Default: deteksi dari nama file.")
    args = ap.parse_args()

    if not os.path.isdir(args.processed_test):
        raise SystemExit(f"[!] --processed-test bukan folder yang ada: {args.processed_test}")
    have_source = bool(args.source) and os.path.isdir(args.source)
    if args.source and not have_source:
        print(f"[!] --source tidak ditemukan: {args.source}\n    -> hanya varian 'training_asli' yang dijalankan "
              f"(cukup untuk memastikan bobot terpasang benar; perbandingan resize dilewati).")
    elif not args.source:
        print("[i] --source tidak diberikan -> hanya varian 'training_asli' yang dijalankan.")

    items = []  # (proc_path, orig_path, kelas)
    missing = 0
    for cls in CLASSES:
        d = find_subdir(args.processed_test, cls)
        if d is None:
            print(f"[!] Subfolder '{cls}' TIDAK ada di --processed-test.")
            print(f"    Isi {args.processed_test}: {peek(args.processed_test)}")
            continue
        src_dir = find_subdir(args.source, cls) if have_source else None
        if have_source and src_dir is None:
            print(f"[!] Subfolder '{cls}' TIDAK ada di --source.")
            print(f"    Isi {args.source}: {peek(args.source)}")
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(EXTS):
                continue
            if not have_source:
                items.append((os.path.join(d, f), None, cls))
                continue
            orig = os.path.join(src_dir, f) if src_dir else None
            if orig and os.path.exists(orig):
                items.append((os.path.join(d, f), orig, cls))
            else:
                missing += 1
    print(f"Gambar test: {len(items)} (file asli tidak ditemukan: {missing})")
    if not items:
        raise SystemExit(
            "[!] Tidak ada pasangan file test <-> file asli.\n"
            "    --processed-test harus folder 'test' yang berisi subfolder Dry/ dan Oily/ (gambar 224x224).\n"
            "    (opsional) --source = folder 'Jenis Kulit2' berisi Dry/ dan Oily/ (gambar asli, nama file sama)."
        )

    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else detect_seeds(args.weights_dir)
    print(f"Seed yang dipakai: {seeds}")
    model = SkinTypeModel(use_real_model=True, weights_dir=args.weights_dir, seeds=seeds)

    preds, pix, outs = {}, {}, {}
    base_arrs = None
    variants = VARIANTS if have_source else {"training_asli": v_training}
    for name, fn in variants.items():
        arrs = [fn(p, o) for p, o, _ in items]
        if name == "training_asli":
            base_arrs = arrs
        pix[name] = float(np.mean([np.abs(a - b).mean() for a, b in zip(arrs, base_arrs)]))
        outs[name] = [model.predict(a) for a in arrs]
        preds[name] = [o["label"] for o in outs[name]]
        print(f"  ... {name} selesai")

    y = [c for _, _, c in items]
    base = preds["training_asli"]
    print("\n=== HASIL (ResNet50, seed {}, {} model, gambar test) ===".format(",".join(map(str, seeds)), "ensemble" if len(seeds) > 1 else "tunggal"))
    print(f"{'varian':<40}{'akurasi':>10}{'beda dari training_asli':>26}{'selisih piksel':>16}")
    for name in variants:
        acc = np.mean([p == t for p, t in zip(preds[name], y)])
        diff = sum(p != b for p, b in zip(preds[name], base))
        print(f"{name:<40}{acc*100:>9.2f}%{diff:>20} gambar{pix[name]:>15.2f}")
    print("\nGambar yang SALAH pada 'training_asli' (P(Oily) = probabilitas dari model):")
    n_err = 0
    for (pp, _, cls), o in zip(items, outs["training_asli"]):
        if o["label"] != cls:
            n_err += 1
            po = o.get("probabilities", {}).get("Oily")
            po_txt = f"P(Oily)={po:.4f}" if po is not None else ""
            print(f"  {os.path.relpath(pp, args.processed_test):<28} asli={cls:<5} -> {o['label']:<5} {po_txt}")
    if n_err == 0:
        print("  (tidak ada)")
    print("\nCara baca:")
    print(" - 'tiruan penuh' harus ~sama dengan 'training_asli' (selisih piksel ~0): itu validasi bahwa file asli cocok.")
    print(" - Selisih piksel besar + banyak prediksi berubah pada 'web_sekarang' = jalur web perlu disamakan dengan dataset.")


if __name__ == "__main__":
    main()