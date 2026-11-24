"""
Penghitung lesi jerawat berbasis YOLOv8.
Model saat ini: YOLOv8s dilatih pada label Acne04-v2 (run B_s42, imgsz 1280, seed 42).
Pengaturan inferensi: imgsz=1280 (sama dengan training) dan NMS IoU=0.50 (dipilih di set validasi);
conf awal 0.25 (belum dituning).
Catatan: label v2 sekitar 3x lebih banyak box daripada label ACNE04 asli, sehingga jumlah yang dikembalikan
adalah "titik lesi terdeteksi" dan TIDAK sebanding dengan ambang Hayashi.
"""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)


class LesionCounter:
    def __init__(self, weights_path: str, conf: float = 0.25, iou: float = 0.50, imgsz: int = 1280):
        from ultralytics import YOLO

        self.model = YOLO(weights_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz

    def detect(self, image_path: str) -> list[list[int]]:
        """Return daftar kotak [x1, y1, x2, y2] (piksel, gambar asli)."""
        results = self.model.predict(
            image_path, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False
        )
        if not results or results[0].boxes is None:
            return []
        return [list(map(int, b[:4])) for b in results[0].boxes.xyxy.tolist()]

    @staticmethod
    def draw_boxes(image_path: str, boxes: list[list[int]],
                   color=(0, 255, 0), thickness: int | None = None, 
                   box_scale: float = 1.0) -> None:
        """
        Gambar kotak berongga di atas gambar dan TIMPA file-nya.
        Panggil HANYA SETELAH semua model selesai inferensi.

        thickness=None -> otomatis menyesuaikan resolusi gambar.
        box_scale -> faktor pengali ukuran kotak (1.6 = sedikit diperbesar agar lebih pas dan tidak terlalu besar).
        """
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            logger.warning("Gagal membaca gambar untuk anotasi: %s", image_path)
            return
        h, w = img.shape[:2]
        base = thickness if thickness is not None else max(2, int(round(max(h, w) / 450)))
        
        for x1, y1, x2, y2 in boxes:
            if box_scale != 1.0:
                # Hitung pusat kotak
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                # Hitung lebar dan tinggi baru berdasarkan skala
                bw = (x2 - x1) * box_scale
                bh = (y2 - y1) * box_scale
                
                # Konversi kembali ke koordinat integer dengan batas gambar (clipping)
                x1 = int(max(0, cx - bw / 2.0))
                y1 = int(max(0, cy - bh / 2.0))
                x2 = int(min(w, cx + bw / 2.0))
                y2 = int(min(h, cy + bh / 2.0))

            # jangan sampai garis menutupi kotak kecil
            t = max(1, min(base, min(x2 - x1, y2 - y1) // 5))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
            
        cv2.imwrite(image_path, img)