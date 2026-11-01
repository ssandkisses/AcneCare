"""
Acne severity classifier.

Final model: ensemble 3 seed (42/123/2026) EfficientNetB0 dilatih pada ACNE04_Ready.
Test 400 gambar: akurasi 0.8525 (rata-rata probabilitas, tanpa TTA).
File model (diekspor dari notebook ACNE04_Severity, sudah diverifikasi 0 mismatch):
  app/ml/weights/severity/severity_ready_seed{42,123,2026}.keras

Preprocessing harus sama dengan pembuatan ACNE04_Ready: resize PIL LANCZOS ke 224x224
(gambar diratakan tanpa crop), piksel mentah 0-255. EfficientNetB0 Keras sudah
punya normalisasi internal, jadi tidak ada preprocess_input dan tidak ada /255.

4 kelas, sesuai urutan training (mild, moderate, severe, very_severe):
  0 = Ringan, 1 = Sedang, 2 = Parah, 3 = Sangat Parah
"""
from __future__ import annotations
import os
import random
import numpy as np

LABELS = ["Ringan", "Sedang", "Parah", "Sangat Parah"]
IMG_SIZE = (224, 224)

# Sengaja TIDAK ada fallback ke nama file lama, supaya model lama tidak termuat diam-diam.
CHECKPOINT_PATTERN = "severity_ready_seed{seed}.keras"


class SeverityModel:
    def __init__(self, use_real_model: bool = False, weights_dir: str | None = None, seeds=None):
        self.use_real_model = use_real_model
        self.weights_dir = weights_dir
        self.seeds = seeds or [42, 123, 2026]
        self._models = []
        if self.use_real_model:
            self._load_real_models()

    def _load_real_models(self):
        import tensorflow as tf

        for seed in self.seeds:
            path = os.path.join(self.weights_dir, CHECKPOINT_PATTERN.format(seed=seed))
            if not os.path.exists(path):
                raise FileNotFoundError(f"Severity checkpoint tidak ditemukan: {path}")
            self._models.append(tf.keras.models.load_model(path, compile=False))

    def predict(self, image_array: "np.ndarray") -> dict:
        """image_array: (224, 224, 3) float, piksel mentah 0-255."""
        if self.use_real_model and self._models:
            return self._predict_real(image_array)
        return self._predict_mock()

    @staticmethod
    def _to_probs(out) -> "np.ndarray":
        """Model keluar softmax (sudah probabilitas). Jika ternyata logits, terapkan softmax."""
        out = np.asarray(out, dtype=np.float64)
        if out.min() < 0 or not np.isclose(out.sum(), 1.0, atol=1e-3):
            e = np.exp(out - out.max())
            return e / e.sum()
        return out

    def predict_from_path(self, image_path: str) -> dict:
        if self.use_real_model and self._models:
            return self._predict_real(self._load_like_training(image_path))
        return self._predict_mock()

    @staticmethod
    def _load_like_training(image_path: str) -> "np.ndarray":
        from app.ml.preprocessing import load_and_preprocess
        return load_and_preprocess(image_path)  # loader tunggal, sama dengan skin type

        # exif_transpose: foto HP sering menyimpan rotasi di EXIF.
        img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        # Sama dengan load_rgb() saat membuat ACNE04_Ready.
        img = img.resize(IMG_SIZE, Image.LANCZOS)
        return np.asarray(img, dtype="float32")  # 0-255

    def _predict_real(self, image_array) -> dict:
        batch = np.expand_dims(np.asarray(image_array, dtype="float32"), axis=0)
        probs_stack = [self._to_probs(m.predict(batch, verbose=0)[0]) for m in self._models]
        avg_probs = np.mean(probs_stack, axis=0)
        idx = int(np.argmax(avg_probs))
        return {
            "label": LABELS[idx],
            "confidence": float(avg_probs[idx]),
            "probabilities": {LABELS[i]: float(p) for i, p in enumerate(avg_probs)},
        }

    def _predict_mock(self) -> dict:
        idx = random.choices(range(len(LABELS)), weights=[0.35, 0.35, 0.2, 0.1])[0]
        probs = np.random.dirichlet(np.ones(len(LABELS)) * 2)
        probs = probs * 0.4
        probs[idx] += 0.6
        probs = probs / probs.sum()
        return {
            "label": LABELS[idx],
            "confidence": float(probs[idx]),
            "probabilities": {LABELS[i]: float(p) for i, p in enumerate(probs)},
        }