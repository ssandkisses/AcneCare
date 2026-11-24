import sys
from pathlib import Path
import cv2
import mediapipe as mp
from ultralytics import YOLO

W = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\acnecare\app\ml\weights\yolo\best_v2_s.pt"
MARGIN = dict(left=0.05, right=0.05, top=0.15, bottom=0.05)  # fraksi lebar/tinggi kotak wajah

img_path = sys.argv[1]
img = cv2.imread(img_path)
H, Wd = img.shape[:2]

# 1. Kotak wajah (MediaPipe, sama dengan gerbang wajah: model_selection=0, conf 0.5)
with mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as fd:
    res = fd.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
if not res.detections:
    sys.exit("Wajah tidak terdeteksi MediaPipe -> filter tidak bisa diterapkan")
bb = res.detections[0].location_data.relative_bounding_box
fx1, fy1 = bb.xmin * Wd, bb.ymin * H
fx2, fy2 = fx1 + bb.width * Wd, fy1 + bb.height * H
fw, fh = fx2 - fx1, fy2 - fy1
ex1, ex2 = fx1 - MARGIN["left"] * fw, fx2 + MARGIN["right"] * fw
ey1, ey2 = fy1 - MARGIN["top"] * fh, fy2 + MARGIN["bottom"] * fh

# 2. YOLO (setelan aplikasi)
r = YOLO(W).predict(img_path, imgsz=1280, conf=0.20, iou=0.5, max_det=1000, verbose=False)[0]
boxes = r.boxes.xyxy.cpu().numpy()

kept, removed = [], []
for b in boxes:
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    (kept if ex1 <= cx <= ex2 and ey1 <= cy <= ey2 else removed).append(b)

# 3. Gambar
out = img.copy()
cv2.rectangle(out, (int(ex1), int(ey1)), (int(ex2), int(ey2)), (255, 128, 0), 2)  # biru: wajah + margin
for b in kept:
    cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 2)
for b in removed:
    cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
dst = Path(img_path).with_name(Path(img_path).stem + "_filter.jpg")
cv2.imwrite(str(dst), out)

print(f"YOLO: {len(boxes)} box | dipertahankan: {len(kept)} | dibuang (di luar wajah): {len(removed)}")
print("Tersimpan:", dst)
