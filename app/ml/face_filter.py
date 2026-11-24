"""
Filter kotak lesi yang jatuh di luar wajah (MediaPipe Face Mesh, garis wajah / face oval).

Aturan aman: filter hanya dipakai jika garis wajah ditemukan DAN utuh di dalam gambar.
Jika tidak (wajah tidak ditemukan, atau foto setengah wajah yang garisnya terpotong tepi
gambar), semua kotak dipertahankan.
"""
from __future__ import annotations
import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)

TOL = 0.04          # toleransi di luar garis wajah, fraksi lebar wajah
EXT = 0.30          # puncak poligon (dahi) dinaikkan sebesar fraksi tinggi wajah ini
MIN_INSIDE = 0.95   # fraksi titik garis wajah yang harus berada di dalam gambar


class FaceOvalFilter:
    def __init__(self, tol: float = TOL, ext: float = EXT, min_inside: float = MIN_INSIDE):
        import mediapipe as mp

        self.tol, self.ext, self.min_inside = tol, ext, min_inside
        self._fm = mp.solutions.face_mesh
        self._mesh = self._fm.FaceMesh(
            static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5
        )
        self._idx = sorted({i for pair in self._fm.FACEMESH_FACE_OVAL for i in pair})
        self._lock = threading.Lock()   # satu inferensi mesh pada satu waktu

    def _hull(self, img):
        import cv2

        h, w = img.shape[:2]
        with self._lock:
            res = self._mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None, 0.0, "no_face"
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[lm[i].x * w, lm[i].y * h] for i in self._idx], dtype=np.float32)

        inside = ((pts[:, 0] >= 0) & (pts[:, 0] <= w) & (pts[:, 1] >= 0) & (pts[:, 1] <= h)).mean()
        if inside < self.min_inside:
            return None, 0.0, "oval_cut_off"

        tol_px = self.tol * float(pts[:, 0].max() - pts[:, 0].min())
        y_top, y_bot = float(pts[:, 1].min()), float(pts[:, 1].max())
        face_h = y_bot - y_top
        y_mid = y_top + 0.45 * face_h
        up = np.clip((y_mid - pts[:, 1]) / (y_mid - y_top), 0, 1)
        pts[:, 1] -= self.ext * face_h * up
        return cv2.convexHull(pts), tol_px, "ok"

    def apply(self, image_path: str, boxes: list[list[int]]):
        """Return (kept, removed, status). Jika status != 'ok', kept = semua kotak."""
        import cv2

        if not boxes:
            return [], [], "no_boxes"
        img = cv2.imread(image_path)
        if img is None:
            return list(boxes), [], "unreadable"
        try:
            hull, tol_px, status = self._hull(img)
        except Exception:
            logger.exception("Face Mesh gagal, semua kotak dipertahankan.")
            return list(boxes), [], "error"
        if hull is None:
            return list(boxes), [], status

        kept, removed = [], []
        for b in boxes:
            c = (float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2))
            d = cv2.pointPolygonTest(hull, c, True)   # >0 di dalam, <0 di luar (piksel)
            (kept if d >= -tol_px else removed).append(b)
        return kept, removed, "ok"
