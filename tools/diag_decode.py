"""
Diagnostik selisih hasil Flask vs notebook (severity 117/142 vs 121/142, skin 45/48 vs 44/48).

Membandingkan dua cara membaca gambar test yang SAMA ke model yang SAMA:
  A) PIL   -> jalur Flask sekarang (Image.open + LANCZOS, no-op karena gambar sudah 224)
  B) TF    -> jalur notebook (tf.io.decode_image + tf.image.resize, seperti image_dataset_from_directory)

Letakkan di acnecare/tools/diag_decode.py, jalankan dari root proyek:
    python tools\\diag_decode.py
lalu sekali lagi dengan oneDNN dimatikan:
    $env:TF_ENABLE_ONEDNN_OPTS="0"; python tools\\diag_decode.py

Skrip ini hanya mengukur. Jangan dipakai untuk memilih loader berdasarkan skor test.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from config import Config  # noqa: E402

SEV_TEST = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\FINAL\test-severity\test"
SKIN_TEST = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\FINAL\test-skintype\test"
SEV_CLASSES = ["mild", "moderate", "severe", "very_severe"]
SKIN_CLASSES = ["dry", "oily"]

print("TensorFlow", tf.__version__, "| Keras", tf.keras.__version__)
print("TF_ENABLE_ONEDNN_OPTS =", os.environ.get("TF_ENABLE_ONEDNN_OPTS", "(tidak diset)"))


def list_images(root, classes):
    paths, labels = [], []
    for ci, cls in enumerate(classes):
        cdir = os.path.join(root, cls)
        for f in sorted(os.listdir(cdir)):
            if f.lower().startswith("source_") and f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(cdir, f))
                labels.append(ci)
    return paths, np.array(labels)


def load_pil(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img = img.resize((224, 224), Image.LANCZOS)
    return np.asarray(img, dtype="float32")


def load_tf(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, (224, 224), method="bilinear").numpy().astype("float32")


def stack(loader, paths):
    return np.stack([loader(p) for p in paths])


def report(name, paths, y, probs_a, probs_b, pred_fn):
    pa, pb = pred_fn(probs_a), pred_fn(probs_b)
    n = len(y)
    print(f"\n[{name}] n={n}")
    print(f"  PIL (Flask)    : {(pa == y).sum()}/{n} = {(pa == y).mean():.4f}")
    print(f"  TF  (notebook) : {(pb == y).sum()}/{n} = {(pb == y).mean():.4f}")
    flips = np.where(pa != pb)[0]
    print(f"  prediksi berbeda antara PIL dan TF: {len(flips)} gambar")
    print(f"  selisih maks probabilitas PIL vs TF: {np.abs(probs_a - probs_b).max():.4f}")
    for i in flips:
        print(f"    {os.path.relpath(paths[i], os.path.dirname(paths[0]))}: benar={y[i]} PIL={pa[i]} TF={pb[i]}")


# ---------------- severity ----------------
paths, y = list_images(SEV_TEST, SEV_CLASSES)
xa, xb = stack(load_pil, paths), stack(load_tf, paths)
print(f"\nSEVERITY: {len(paths)} gambar | selisih piksel PIL vs TF: rata-rata {np.abs(xa - xb).mean():.3f}, maks {np.abs(xa - xb).max():.0f}")

models = [
    tf.keras.models.load_model(
        os.path.join(Config.SEVERITY_WEIGHTS_DIR, f"severity_ready_seed{s}.keras"), compile=False
    )
    for s in Config.SEVERITY_SEEDS
]
pa = np.mean([m.predict(xa, batch_size=32, verbose=0) for m in models], axis=0)
pb = np.mean([m.predict(xb, batch_size=32, verbose=0) for m in models], axis=0)
report("severity", paths, y, pa, pb, lambda p: p.argmax(1))

# ---------------- skin type ----------------
paths, y = list_images(SKIN_TEST, SKIN_CLASSES)
xa, xb = stack(load_pil, paths), stack(load_tf, paths)
print(f"\nSKIN TYPE: {len(paths)} gambar | selisih piksel PIL vs TF: rata-rata {np.abs(xa - xb).mean():.3f}, maks {np.abs(xa - xb).max():.0f}")

skin = tf.keras.models.load_model(
    os.path.join(Config.SKIN_TYPE_WEIGHTS_DIR, "skintype_resnet50_final.keras"), compile=False
)
pre = tf.keras.applications.resnet50.preprocess_input


def p_oily(x):
    out = skin.predict(pre(x.copy()), batch_size=32, verbose=0)
    return out[:, 0] if out.shape[1] == 1 else out[:, 1]


qa, qb = p_oily(xa), p_oily(xb)
report("skin type", paths, y, qa, qb, lambda p: (p >= 0.5).astype(int))
