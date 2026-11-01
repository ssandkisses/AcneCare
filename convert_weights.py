import os
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models

WEIGHTS_DIR = "app/ml/weights/severity"
SEEDS = [42, 123, 2026]
LABELS_COUNT = 4

print("Memulai konversi weights dari .weights.h5 ke .keras ...")

base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(LABELS_COUNT, activation="softmax"),
])

for seed in SEEDS:
    h5_path = os.path.join(WEIGHTS_DIR, f"best_efficientnetb0_seed{seed}.weights.h5")
    keras_path = os.path.join(WEIGHTS_DIR, f"best_efficientnetb0_seed{seed}.keras")

    if os.path.exists(h5_path):
        print(f"Loading {h5_path} ...")
        model.load_weights(h5_path)
        model.save(keras_path)
        print(f"-> Berhasil dikonversi ke {keras_path}")
    else:
        print(f"File {h5_path} tidak ditemukan!")

print("\nKonversi selesai!")