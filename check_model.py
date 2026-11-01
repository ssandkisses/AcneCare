import tensorflow as tf

path = "app/ml/weights/skin_type/skin_type_resnet50_seed42_best.keras"
model = tf.keras.models.load_model(path)

print("=" * 60)
print("MODEL INPUT SHAPE:", model.input_shape)
print("=" * 60)
print("LAYERS (first 5):")
for i, layer in enumerate(model.layers[:5]):
    print(f"  [{i}] {layer.name}  —  {type(layer).__name__}")
print("=" * 60)

import numpy as np
from PIL import Image
import sys

if len(sys.argv) < 2:
    print("Usage: python check_model.py path/to/a/test/photo.jpg")
    sys.exit(1)

img = Image.open(sys.argv[1]).convert("RGB").resize((224, 224))
raw = np.asarray(img, dtype="float32")

from tensorflow.keras.applications.resnet50 import preprocess_input

batch_a = preprocess_input(np.expand_dims(raw.copy(), axis=0))
pred_a = model.predict(batch_a, verbose=0)[0][0]

batch_b = np.expand_dims(raw.copy(), axis=0)
pred_b = model.predict(batch_b, verbose=0)[0][0]

print(f"Case A (external preprocess_input applied): {pred_a:.6f}")
print(f"Case B (raw pixels, no external preprocessing): {pred_b:.6f}")
print("=" * 60)
print("If Case A is stuck near 0.0 or 1.0 (saturated) but Case B looks like")
print("a normal probability (somewhere between 0.1 and 0.9), the model")
print("already has preprocessing built in — use Case B's approach.")