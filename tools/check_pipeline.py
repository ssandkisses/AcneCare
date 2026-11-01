"""
Verifikasi jalur Flask (AcneCarePipeline.run) pada data test final.

Letakkan di:  acnecare/tools/check_pipeline.py
Jalankan dari root proyek (folder acnecare, venv aktif):
    python tools\\check_pipeline.py

Target (hanya gambar source_, tanpa aug_):
    severity   121/142 = 0.8521   (ensemble 3 seed EfficientNetB0)
    skin type   44/48  = 0.9167   (ResNet50 seed 42)

Catatan:
- Gerbang wajah dimatikan (ACNECARE_SKIP_FACE_GATE=1) karena gambar test berupa crop.
- YOLO dimatikan di skrip ini: label severity tidak bergantung padanya
  (ENABLE_YOLO_OVERRIDE=False) dan ini mencegah draw_boxes menyentuh gambar test.
- Tes ini TIDAK untuk menyetel preprocessing. Kalau angka meleset, kirim outputnya.
"""
import csv
import os
import sys
from collections import Counter

# --- lokasi data test ---------------------------------------------------------
SEV_TEST = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\FINAL\test-severity\test"
SKIN_TEST = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\FINAL\test-skintype\test"

# nama folder (huruf kecil) -> label yang dikeluarkan pipeline
SEV_MAP = {"mild": "Ringan", "moderate": "Sedang", "severe": "Parah", "very_severe": "Sangat Parah"}
SKIN_MAP = {"dry": "Dry", "oily": "Oily"}

SEV_TARGET = (121, 142)
SKIN_TARGET = (44, 48)

# --- siapkan lingkungan -------------------------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ["ACNECARE_SKIP_FACE_GATE"] = "1"

from config import Config  # noqa: E402

cfg = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
print("USE_REAL_MODELS =", cfg["USE_REAL_MODELS"])
if not cfg["USE_REAL_MODELS"]:
    sys.exit("BERHENTI: USE_REAL_MODELS bukan true -> model tiruan dipakai, hasil tidak berarti.")
print("SEVERITY_SEEDS  =", cfg["SEVERITY_SEEDS"])

try:
    from app.ml import pipeline as pipeline_module  # noqa: E402
except ImportError as e:
    sys.exit(f"Gagal import app.ml.pipeline: {e}")

print("ENABLE_YOLO_OVERRIDE =", getattr(pipeline_module, "ENABLE_YOLO_OVERRIDE", "(tidak ada!)"))
if getattr(pipeline_module, "ENABLE_YOLO_OVERRIDE", None) is not False:
    sys.exit("BERHENTI: tambahkan ENABLE_YOLO_OVERRIDE = False di pipeline.py (dan pakai di run()).")

pipe = pipeline_module.AcneCarePipeline(cfg)
pipe.lesion_counter = None  # YOLO tidak dipakai di tes ini


def list_images(root):
    """Kembalikan [(kelas_folder, path)] hanya untuk file source_*."""
    items = []
    if not os.path.isdir(root):
        sys.exit(f"Folder tidak ditemukan: {root}")
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for f in sorted(os.listdir(cdir)):
            if f.lower().startswith("source_") and f.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((cls, os.path.join(cdir, f)))
    return items


def run_set(name, root, attr, mapping, target, rows):
    items = list_images(root)
    unknown = {c for c, _ in items if c.lower() not in mapping}
    if unknown:
        sys.exit(f"[{name}] nama folder kelas tidak dikenal: {sorted(unknown)} (harapan: {sorted(mapping)})")

    ok = 0
    confusion = Counter()
    for cls, path in items:
        result = pipe.run(path)
        if not result.success:
            print("GAGAL", os.path.basename(path), result.error)
            continue
        pred = getattr(result, attr)["label"]
        true = mapping[cls.lower()]
        hit = pred == true
        ok += hit
        confusion[(true, pred)] += 1
        rows.append([name, cls, os.path.basename(path), true, pred, int(hit)])
        if not hit:
            print(f"SALAH [{name}] {cls}/{os.path.basename(path)}: {true} -> {pred}")

    total = len(items)
    print(f"\n{name}: {ok}/{total} = {ok / max(total, 1):.4f}   (target {target[0]}/{target[1]} = {target[0] / target[1]:.4f})")
    if total != target[1]:
        print(f"  PERINGATAN: jumlah gambar source_ {total}, seharusnya {target[1]} -> cek folder test-nya.")
    labels = sorted({t for t, _ in confusion} | {p for _, p in confusion})
    print("  confusion (baris = benar, kolom = prediksi):", labels)
    for t in labels:
        print("  ", t.ljust(13), [confusion[(t, p)] for p in labels])
    print()
    return ok, total


rows = []
print("\n=== SEVERITY ===")
run_set("severity", SEV_TEST, "severity", SEV_MAP, SEV_TARGET, rows)
print("=== SKIN TYPE ===")
run_set("skin_type", SKIN_TEST, "skin_type", SKIN_MAP, SKIN_TARGET, rows)

out_csv = os.path.join(ROOT, "tools", "check_pipeline_results.csv")
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["set", "folder", "file", "true", "pred", "correct"])
    w.writerows(rows)
print("Detail per gambar disimpan di:", out_csv)
