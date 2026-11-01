from __future__ import annotations
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)

# Peta orientasi EXIF -> transformasi (sama dengan ImageOps.exif_transpose)
_ORIENT = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def load_and_preprocess(image_path: str) -> "np.ndarray":
    """Satu-satunya loader gambar untuk severity dan skin type.

    Urutan sama dengan pipeline training: decode memakai TensorFlow (decoder yang dipakai
    saat training/validasi), lalu resize PIL LANCZOS ke 224x224 (sama dengan pembuatan
    ACNE04_Ready dan Jenis_Kulit2_Ready). Hasil: float32 piksel mentah 0-255.
    Normalisasi model dilakukan di wrapper masing-masing.
    """
    try:
        import tensorflow as tf

        with Image.open(image_path) as im:
            orientation = im.getexif().get(274, 1)  # tag EXIF Orientation
        data = tf.io.read_file(image_path)
        arr = tf.io.decode_image(data, channels=3, expand_animations=False).numpy()
        img = Image.fromarray(arr)  # uint8 RGB
        if orientation in _ORIENT:  # TF tidak membaca EXIF, jadi diterapkan manual
            img = img.transpose(_ORIENT[orientation])
    except Exception:
        # Format tak umum (mis. CMYK): jatuh ke Pillow supaya unggahan tetap terproses.
        img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")

    img = img.resize(IMG_SIZE, Image.LANCZOS)
    return np.asarray(img, dtype="float32")