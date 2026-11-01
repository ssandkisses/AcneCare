"""
MediaPipe Face Detection wrapper.

Thesis reference: 3.4.4.3 Activity Diagram — face validation is the gate
before an uploaded image is passed to the AI Engine. If no face is
detected, the flow loops back to the upload step.

Real MediaPipe is NOT imported at module load time so this app can run
end-to-end (routes, DB, KBS, UI) without the ML dependencies installed.
When Config.USE_REAL_MODELS is true, `mediapipe` must be installed
(see requirements.txt) and this module switches to the real detector.
"""
from __future__ import annotations
import random
from dataclasses import dataclass


@dataclass
class FaceDetectionResult:
    face_found: bool
    confidence: float = 0.0


class FaceDetector:
    """
    model_selection=0 (short-range) dipilih berdasarkan evaluasi lokal:
    pada 146 gambar test ACNE04 (kebanyakan close-up) model full-range (=1) hanya
    meloloskan 39.7%, sedangkan short-range (=0) meloloskan 95.9% pada ambang 0.5,
    dengan 4/46 foto non-wajah salah lolos. Ambang 0.6+ menolak lebih banyak wajah
    berjerawat parah (very_severe turun dari 71.4% ke 50%), jadi ambang 0.5 dipertahankan.
    """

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

    def _detect_real(self, image_path: str) -> FaceDetectionResult:
        import cv2

        image = cv2.imread(image_path)
        if image is None:
            return FaceDetectionResult(face_found=False)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        if not results.detections:
            return FaceDetectionResult(face_found=False)

        best = max(results.detections, key=lambda d: d.score[0])
        return FaceDetectionResult(face_found=True, confidence=float(best.score[0]))

    def _detect_mock(self, image_path: str) -> FaceDetectionResult:
        # Deterministic-ish mock: almost always "finds a face" so the pipeline
        # is exercisable end-to-end during development.
        found = random.random() > 0.05
        confidence = round(random.uniform(0.75, 0.99), 4) if found else 0.0
        return FaceDetectionResult(face_found=found, confidence=confidence)