"""
Aturan hybrid (safety net) CNN + YOLO untuk klasifikasi tingkat keparahan.

Keputusan utama TETAP dari EfficientNetB0. YOLO hanya mengoreksi jika:
  - CNN memprediksi Ringan atau Sedang, DAN
  - jumlah lesi hasil YOLO > 20  (batas kriteria Hayashi untuk Parah)
Label hasil koreksi ditentukan oleh aturan Hayashi (21-50 = Parah, >50 = Sangat Parah).

Fungsi di file ini murni (tanpa TensorFlow/YOLO) supaya gampang diuji.
"""
from __future__ import annotations

LESION_THRESHOLD = 20       # > 20 lesi -> minimal Parah
VERY_SEVERE_THRESHOLD = 50  # > 50 lesi -> Sangat Parah
MILD_MAX = 5                # 0-5 Ringan, 6-20 Sedang

LOW_SEVERITY = ("Ringan", "Sedang")


def hayashi_label(lesion_count: int) -> str:
    if lesion_count <= MILD_MAX:
        return "Ringan"
    if lesion_count <= LESION_THRESHOLD:
        return "Sedang"
    if lesion_count <= VERY_SEVERE_THRESHOLD:
        return "Parah"
    return "Sangat Parah"


def apply_safety_net(cnn_pred: dict, lesion_count: int | None) -> dict:
    """
    cnn_pred: output SeverityModel.predict() -> {label, confidence, probabilities}
    lesion_count: jumlah lesi YOLO (None kalau YOLO tidak tersedia)

    Return dict dengan format yang sama seperti cnn_pred + field tambahan:
      cnn_label, cnn_confidence, corrected_by_yolo
    """
    result = dict(cnn_pred)
    result["cnn_label"] = cnn_pred["label"]
    result["cnn_confidence"] = cnn_pred["confidence"]
    result["corrected_by_yolo"] = False

    if (
        lesion_count is not None
        and cnn_pred["label"] in LOW_SEVERITY
        and lesion_count > LESION_THRESHOLD
    ):
        new_label = hayashi_label(lesion_count)
        result["label"] = new_label
        # Confidence = probabilitas CNN untuk label akhir (bukan angka karangan).
        # Biasanya rendah karena CNN awalnya memilih kelas lain.
        result["confidence"] = float(cnn_pred["probabilities"].get(new_label, 0.0))
        result["corrected_by_yolo"] = True

    return result