from __future__ import annotations
import logging
import random
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class FaceDetectionResult:
    face_found: bool
    confidence: float = 0.0
    too_many_faces: bool = False


class FaceDetector:
    def __init__(self, use_real_model: bool = False, min_confidence: float = 0.5,
                 model_selection: int = 0):
        self.use_real_model = use_real_model
        self.min_confidence = min_confidence
        self.model_selection = model_selection
        self._detector = None
        if self.use_real_model:
            self._load_real_detector()

    def _load_real_detector(self):
        # import kept local so the rest of the app works without mediapipe installed
        import mediapipe as mp

        self._mp_face = mp.solutions.face_detection
        self._detector = self._mp_face.FaceDetection(
            model_selection=self.model_selection,
            min_detection_confidence=self.min_confidence,
        )

    def detect(self, image_path: str) -> FaceDetectionResult:
        if self.use_real_model and self._detector is not None:
            return self._detect_real(image_path)
        return self._detect_mock(image_path)

    @staticmethod
    def _box_iou(box_a: tuple[float, float, float, float],
                 box_b: tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    @staticmethod
    def _detection_box(detection) -> tuple[float, float, float, float]:
        rel = detection.location_data.relative_bounding_box
        x1 = float(rel.xmin)
        y1 = float(rel.ymin)
        x2 = x1 + float(rel.width)
        y2 = y1 + float(rel.height)
        return (x1, y1, x2, y2)

    def _detect_real(self, image_path: str) -> FaceDetectionResult:
        import cv2

        image = cv2.imread(image_path)
        if image is None:
            return FaceDetectionResult(face_found=False)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        if not results.detections:
            return FaceDetectionResult(face_found=False)

        scores = [round(float(d.score[0]), 4) for d in results.detections]

        sorted_dets = sorted(results.detections, key=lambda d: float(d.score[0]), reverse=True)
        best = sorted_dets[0]
        best_box = self._detection_box(best)

        valid_dets = [best]
        for det in sorted_dets[1:]:
            det_score = float(det.score[0])
            det_box = self._detection_box(det)
            if det_score < 0.60:
                continue
            if self._box_iou(best_box, det_box) > 0.35:
                continue
            valid_dets.append(det)

        logger.info(
            "[FACE-DETECT] awal=%d -> valid=%d | scores=%s",
            len(results.detections),
            len(valid_dets),
            scores,
        )

        if len(valid_dets) > 1:
            return FaceDetectionResult(face_found=False, too_many_faces=True)
        # -------------------------------------------------------------

        return FaceDetectionResult(face_found=True, confidence=float(best.score[0]))

    def _detect_mock(self, image_path: str) -> FaceDetectionResult:
        found = random.random() > 0.05
        confidence = round(random.uniform(0.75, 0.99), 4) if found else 0.0
        return FaceDetectionResult(face_found=found, confidence=confidence)