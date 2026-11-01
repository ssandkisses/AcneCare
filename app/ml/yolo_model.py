"""
Penghitung lesi jerawat berbasis YOLOv8 (model clean: train_clean, YOLOv8n).
Parameter inferensi disamakan dengan notebook evaluasi: conf=0.125, iou=0.50.
"""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)


class LesionCounter:
    def __init__(self, weights_path: str, conf: float = 0.125, iou: float = 0.50):
        from ultralytics import YOLO

        self.model = YOLO(weights_path)
        self.conf = conf
        self.iou = iou

    def detect(self, image_path: str) -> list[list[int]]:
        """Return daftar kotak [x1, y1, x2, y2] (piksel, gambar asli)."""
        results = self.model.predict(
            image_path, conf=self.conf, iou=self.iou, verbose=False
        )
        if not results or results[0].boxes is None:
            return []
        return [list(map(int, b[:4])) for b in results[0].boxes.xyxy.tolist()]

    @staticmethod
    def draw_boxes(image_path: str, boxes: list[list[int]],
                   color=(0, 255, 0), thickness: int | None = None) -> None:
        """
        Gambar kotak berongga di atas gambar dan TIMPA file-nya.
        Panggil HANYA SETELAH semua model selesai inferensi.

        thickness=None -> otomatis menyesuaikan resolusi gambar (foto besar yang
        diperkecil di browser tetap menampakkan garis). Isi angka untuk menimpa.
        """
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            logger.warning("Gagal membaca gambar untuk anotasi: %s", image_path)
            return
        h, w = img.shape[:2]
        base = thickness if thickness is not None else max(2, int(round(max(h, w) / 450)))
        for x1, y1, x2, y2 in boxes:
            # jangan sampai garis menutupi kotak kecil
            t = max(1, min(base, min(x2 - x1, y2 - y1) // 5))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        cv2.imwrite(image_path, img)