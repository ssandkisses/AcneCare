"""
Orchestrates the full inference flow (Activity Diagram, Gambar 3.16):

  upload -> validate -> MediaPipe face validation -> (fail -> loop back)
         -> YOLO lesion counting
         -> preprocessing (gambar BERSIH) -> severity CNN + skin type CNN
         -> hybrid safety net (CNN mild/moderate + lesi > 20 -> koreksi Hayashi)
         -> KBS -> combined result
         -> (terakhir) gambar kotak lesi ke file untuk ditampilkan
"""
from __future__ import annotations
import logging
import os
from dataclasses import dataclass, field

from app.ml.face_detection import FaceDetector
from app.ml.severity_model import SeverityModel
from app.ml.skin_type_model import SkinTypeModel
from app.ml.preprocessing import load_and_preprocess
from app.ml.yolo_model import LesionCounter
from app.ml.hybrid import apply_safety_net
from app.kbs.rules import get_recommendation

logger = logging.getLogger(__name__)
# Log INFO ([YOLO]/[CNN]/[HYBRID]) harus tampil di terminal. Handler dipasang sendiri
# supaya tidak bergantung pada konfigurasi logging Flask/TensorFlow/absl.
logger.setLevel(logging.INFO)
if not any(getattr(h, "_acnecare", False) for h in logger.handlers):
    _handler = logging.StreamHandler()  # stderr -> terminal VS Code
    _handler._acnecare = True
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", "%H:%M:%S")
    )
    logger.addHandler(_handler)
logger.propagate = False  # cegah log ganda atau ditelan handler lain

# Path absolut relatif ke file ini -> tidak tergantung folder tempat flask dijalankan
YOLO_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "weights", "yolo", "best.pt"
)
YOLO_CONF = 0.125
YOLO_IOU = 0.50
ENABLE_YOLO_OVERRIDE = False   # keputusan final: severity = ensemble CNN murni; YOLO hanya info jumlah lesi

@dataclass
class PipelineResult:
    success: bool
    error: str | None = None
    face_confidence: float = 0.0
    lesion_count: int = 0
    severity: dict = field(default_factory=dict)
    skin_type: dict = field(default_factory=dict)
    recommendation: dict = field(default_factory=dict)


class AcneCarePipeline:
    """Instantiated once at app startup and reused across requests."""

    def __init__(self, config):
        self.face_detector = FaceDetector(use_real_model=config["USE_REAL_MODELS"])
        self.severity_model = SeverityModel(
            use_real_model=config["USE_REAL_MODELS"],
            weights_dir=config["SEVERITY_WEIGHTS_DIR"],
            seeds=config["SEVERITY_SEEDS"],
        )
        self.skin_type_model = SkinTypeModel(
            use_real_model=config["USE_REAL_MODELS"],
            weights_dir=config["SKIN_TYPE_WEIGHTS_DIR"],
            seeds=config["SKIN_TYPE_SEEDS"],
        )

        # Khusus PENGUJIAN: lewati gerbang wajah (mis. untuk gambar close-up ACNE04).
        # Aktifkan dengan env var ACNECARE_SKIP_FACE_GATE=1. Jangan dipakai di produksi.
        self.skip_face_gate = os.environ.get("ACNECARE_SKIP_FACE_GATE") == "1"
        if self.skip_face_gate:
            logger.warning("ACNECARE_SKIP_FACE_GATE=1 -> validasi wajah DIMATIKAN (mode uji).")

        self.lesion_counter = None
        if os.path.exists(YOLO_WEIGHTS_PATH):
            self.lesion_counter = LesionCounter(
                YOLO_WEIGHTS_PATH, conf=YOLO_CONF, iou=YOLO_IOU
            )
        else:
            logger.warning(
                "Model YOLO tidak ditemukan di %s -> hybrid nonaktif (CNN murni).",
                YOLO_WEIGHTS_PATH,
            )

    def run(self, image_path: str) -> PipelineResult:
        face_confidence = 0.0
        if not self.skip_face_gate:
            face_result = self.face_detector.detect(image_path)
            if not face_result.face_found:
                return PipelineResult(
                    success=False,
                    error="Wajah tidak terdeteksi pada gambar. Silakan unggah ulang dengan foto wajah yang jelas.",
                )
            face_confidence = face_result.confidence

        # 1. Hitung lesi (YOLO) -- gambar belum diubah apa pun
        boxes: list[list[int]] = []
        lesion_count = 0
        if self.lesion_counter is not None:
            try:
                boxes = self.lesion_counter.detect(image_path)
                lesion_count = len(boxes)
                logger.info("[YOLO] Total lesi terdeteksi: %d", lesion_count)
            except Exception:
                logger.exception("YOLO gagal, lanjut dengan CNN murni.")
                boxes, lesion_count = [], 0

        # 2. Klasifikasi CNN pada gambar BERSIH (tanpa kotak)
        image_array = load_and_preprocess(image_path)  # dipakai skin type
        cnn_severity = self.severity_model.predict_from_path(image_path)
        logger.info(
            "[CNN] %s (%.1f%%) | probs=%s",
            cnn_severity["label"], cnn_severity["confidence"] * 100,
            {k: round(v, 3) for k, v in cnn_severity["probabilities"].items()},
        )
        skin_type_pred = self.skin_type_model.predict(image_array)

        # 3. Hybrid safety net: YOLO hanya mengoreksi mild/moderate -> severe/very_severe
        yolo_ran = self.lesion_counter is not None
        if ENABLE_YOLO_OVERRIDE:
            severity_pred = apply_safety_net(
                cnn_severity, lesion_count if yolo_ran else None
            )
        else:
            severity_pred = {
                **cnn_severity,
                "cnn_label": cnn_severity["label"],
                "cnn_confidence": cnn_severity["confidence"],
                "corrected_by_yolo": False,
            }
        if severity_pred["corrected_by_yolo"]:
            logger.info(
                "[HYBRID] CNN=%s dikoreksi YOLO -> %s (lesi=%d)",
                severity_pred["cnn_label"], severity_pred["label"], lesion_count,
            )

        recommendation = get_recommendation(
            severity_label=severity_pred["label"],
            skin_type_label=skin_type_pred["label"],
        )

        # 4. Terakhir: gambar kotak lesi ke file (hanya untuk tampilan hasil)
        if boxes:
            try:
                LesionCounter.draw_boxes(image_path, boxes)
            except Exception:
                logger.exception("Gagal menggambar kotak lesi (diabaikan).")

        return PipelineResult(
            success=True,
            face_confidence=face_confidence,
            lesion_count=lesion_count,
            severity=severity_pred,
            skin_type=skin_type_pred,
            recommendation=recommendation,
        )