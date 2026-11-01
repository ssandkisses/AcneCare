"""
Skin type classifier (Dry / Oily).

Final model: ResNet50 seed 42, dilatih pada Jenis_Kulit2_Ready.
Test source_ 48 gambar: akurasi 0.9167.
File model: app/ml/weights/skin_type/skintype_resnet50_final.keras
Keluaran: satu neuron sigmoid = P(Oily). Urutan kelas: Dry=0, Oily=1.

Preprocessing harus sama dengan training: resize PIL LANCZOS ke 224x224 (di
preprocessing.py), lalu resnet50.preprocess_input DI SINI (tidak ada di dalam model).
"""
from __future__ import annotations
import os
import random
import numpy as np

LABELS = ["Dry", "Oily"]  # Dry=0, Oily=1
IMG_SIZE = (224, 224)

# Sengaja TIDAK ada fallback ke nama file lama.
CHECKPOINT = "skintype_resnet50_final.keras"


class SkinTypeModel:
    def __init__(self, use_real_model: bool = False, weights_dir: str | None = None, seeds=None):
        self.use_real_model = use_real_model
        self.weights_dir = weights_dir
        self.seeds = seeds  # tidak dipakai: model final satu file (seed 42)
        self._models = []
        if self.use_real_model:
            self._load_real_models()

    def _load_real_models(self):
        import tensorflow as tf

        path = os.path.join(self.weights_dir, CHECKPOINT)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Skin type checkpoint tidak ditemukan: {path}")
        model = tf.keras.models.load_model(path, compile=False)
        n_out = model.output_shape[-1]
        if n_out not in (1, 2):
            raise ValueError(f"Output model skin type tidak dikenali (units={n_out}): {path}")
        self._models = [model]

    @staticmethod
    def _to_p_oily(out) -> float:
        """Ubah output model jadi P(Oily).
        - Satu neuron sigmoid -> langsung P(Oily)  (model final)
        - Dense(2, softmax)   -> indeks 1 = P(Oily)
        """
        out = np.asarray(out, dtype=np.float64).reshape(-1)
        if out.size == 1:
            return float(out[0])
        if out.min() < 0 or not np.isclose(out.sum(), 1.0, atol=1e-3):  # logits -> softmax
            e = np.exp(out - out.max())
            out = e / e.sum()
        return float(out[1])

    def predict(self, image_array: "np.ndarray") -> dict:
        """image_array: (224, 224, 3) float, piksel mentah 0-255."""
        if self.use_real_model and self._models:
            return self._predict_real(image_array)
        return self._predict_mock()

    def _predict_real(self, image_array) -> dict:
        from tensorflow.keras.applications.resnet50 import preprocess_input

        batch = np.expand_dims(np.asarray(image_array, dtype="float32"), axis=0).copy()
        batch = preprocess_input(batch)
        scores = [self._to_p_oily(m.predict(batch, verbose=0)[0]) for m in self._models]
        p_oily = float(np.mean(scores))
        idx = 1 if p_oily >= 0.5 else 0
        confidence = p_oily if idx == 1 else 1 - p_oily
        return {
            "label": LABELS[idx],
            "confidence": confidence,
            "probabilities": {"Dry": 1 - p_oily, "Oily": p_oily},
        }

    def _predict_mock(self) -> dict:
        p_oily = random.betavariate(2, 2)
        idx = 1 if p_oily >= 0.5 else 0
        confidence = p_oily if idx == 1 else 1 - p_oily
        return {
            "label": LABELS[idx],
            "confidence": confidence,
            "probabilities": {"Dry": 1 - p_oily, "Oily": p_oily},
        }