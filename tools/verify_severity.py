"""
Verifikasi model severity di lingkungan web (PC lokal) terhadap hasil notebook.

Jalankan dari root project (venv yang sama dengan Flask):
  python tools/verify_severity.py --test-dir "PATH/ACNE04_fixed/test"

--test-dir berisi subfolder mild/ moderate/ severe/ very_severe/ (146 gambar test resmi).
Ekspektasi: ensemble .weights.h5 + preprocessing "tf_exact" = 79.45% (116/146).
"""
import argparse
import glob
import os

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

LABELS = ["mild", "moderate", "severe", "very_severe"]
SEEDS = [42, 123, 2026]
SIZE = (224, 224)


def build_notebook_model():
    base = EfficientNetB0(include_top=False, weights="imagenet",
                          input_shape=(*SIZE, 3), pooling="avg")
    inputs = keras.Input(shape=(*SIZE, 3))
    x = base(inputs, training=False)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(4, activation=None)(x)
    return keras.Model(inputs, outputs)


def to_probs(out):
    out = np.asarray(out, dtype=np.float64)
    if out.min() < 0 or not np.isclose(out.sum(), 1.0, atol=1e-3):
        e = np.exp(out - out.max())
        return e / e.sum()
    return out


def load_set(wdir, kind):
    models = []
    for seed in SEEDS:
        if kind == "h5":
            m = build_notebook_model()
            m.load_weights(os.path.join(wdir, f"best_efficientnetb0_seed{seed}.weights.h5"))
        else:
            m = keras.models.load_model(
                os.path.join(wdir, f"best_efficientnetb0_seed{seed}.keras"), compile=False)
        models.append(m)
    return models


# --- tiga cara preprocessing ---
def pre_tf_exact(path):      # persis notebook
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    return tf.image.resize(img, SIZE, method="bilinear").numpy()


def pre_pil_old(path):       # preprocessing.py lama di web
    return np.asarray(Image.open(path).convert("RGB").resize(SIZE), dtype="float32")


def pre_web_new(path):       # SeverityModel._load_like_training
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return tf.image.resize(np.asarray(img, dtype=np.uint8), SIZE, method="bilinear").numpy()


PRE = {"tf_exact": pre_tf_exact, "pil_old": pre_pil_old, "web_new": pre_web_new}


def ensemble_probs(models, arrs):
    batch = preprocess_input(np.stack(arrs).astype("float32"))
    per_model = []
    for m in models:
        out = m(batch, training=False).numpy()
        per_model.append(np.stack([to_probs(o) for o in out]))
    return np.mean(per_model, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--weights-dir", default=os.path.join("app", "ml", "weights", "severity"))
    args = ap.parse_args()

    paths, y = [], []
    for i, cls in enumerate(LABELS):
        ps = sorted(glob.glob(os.path.join(args.test_dir, cls, "*.*")))
        paths += ps
        y += [i] * len(ps)
    y = np.array(y)
    print(f"Gambar test: {len(paths)}  (ekspektasi 146)\n")
    if not paths:
        raise SystemExit(
            f"\n[!] Tidak ada gambar di '{args.test_dir}'.\n"
            "    Ganti --test-dir dengan path folder test yang SEBENARNYA "
            "(berisi subfolder mild/ moderate/ severe/ very_severe/)."
        )

    arrs = {}
    for name, fn in PRE.items():
        print(f"Preprocessing {name} ...")
        arrs[name] = [fn(p) for p in paths]

    results, probs_store = {}, {}
    for kind in ("h5", "keras"):
        try:
            models = load_set(args.weights_dir, kind)
        except Exception as e:
            print(f"\n[!] Gagal memuat set '{kind}': {type(e).__name__}: {e}")
            continue
        for name in PRE:
            pr = np.concatenate([ensemble_probs(models, arrs[name][i:i + 16])
                                 for i in range(0, len(paths), 16)])
            probs_store[(kind, name)] = pr
            acc = float((pr.argmax(1) == y).mean())
            results[(kind, name)] = acc
            print(f"  {kind:<6} + {name:<9} -> akurasi {acc*100:.2f}% "
                  f"({int(round(acc*len(y)))}/{len(y)})")

    print("\n=== RINGKASAN ===")
    for (kind, name), acc in results.items():
        print(f"{kind:<6} {name:<9} {acc*100:6.2f}%")

    if ("h5", "tf_exact") in probs_store and ("keras", "tf_exact") in probs_store:
        d = np.abs(probs_store[("h5", "tf_exact")] - probs_store[("keras", "tf_exact")])
        print(f"\nSelisih probabilitas .weights.h5 vs .keras (preprocessing sama): "
              f"max={d.max():.6f}, rata-rata={d.mean():.6f}")
        print("  -> ~0 berarti file .keras setara dengan bobot hasil training.")

    for kind in ("h5", "keras"):
        if (kind, "tf_exact") in probs_store:
            base = probs_store[(kind, "tf_exact")].argmax(1)
            for name in ("pil_old", "web_new"):
                if (kind, name) in probs_store:
                    n = int((probs_store[(kind, name)].argmax(1) != base).sum())
                    print(f"[{kind}] {name}: {n} dari {len(y)} prediksi beda dari tf_exact")


if __name__ == "__main__":
    main()