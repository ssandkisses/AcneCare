import sys
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

W = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\acnecare\app\ml\weights\yolo\best_v2_s.pt"
TOL = 0.16   # toleransi di luar garis wajah, fraksi lebar wajah
EXT = 0.30   # puncak poligon (dahi) naik sebesar fraksi tinggi wajah ini

img_path = sys.argv[1]
img = cv2.imread(img_path)
H, Wd = img.shape[:2]

# 1. Garis luar wajah (Face Mesh, face oval)
fm = mp.solutions.face_mesh
with fm.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5) as mesh:
    res = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
if not res.multi_face_landmarks:
    sys.exit("Face Mesh tidak menemukan wajah -> filter tidak bisa diterapkan")
lm = res.multi_face_landmarks[0].landmark
idx = sorted({i for pair in fm.FACEMESH_FACE_OVAL for i in pair})
pts = np.array([[lm[i].x * Wd, lm[i].y * H] for i in idx], dtype=np.float32)
face_w = pts[:, 0].max() - pts[:, 0].min()
tol_px = TOL * face_w

# 2. Perluas bagian atas poligon (dahi) ke atas; area sejajar mata dan di bawahnya tetap
y_top, y_bot = pts[:, 1].min(), pts[:, 1].max()
face_h = y_bot - y_top
y_mid = y_top + 0.45 * face_h
up = np.clip((y_mid - pts[:, 1]) / (y_mid - y_top), 0, 1)
pts[:, 1] -= EXT * face_h * up
hull = cv2.convexHull(pts)

# 3. YOLO (setelan aplikasi)
r = YOLO(W).predict(img_path, imgsz=1280, conf=0.20, iou=0.5, max_det=1000, verbose=False)[0]
boxes = r.boxes.xyxy.cpu().numpy()

kept, removed = [], []
for b in boxes:
    c = (float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2))
    d = cv2.pointPolygonTest(hull, c, True)   # >0 di dalam, <0 di luar (piksel)
    (kept if d >= -tol_px else removed).append(b)

# 4. Gambar: biru = garis wajah, hijau = dipertahankan, merah = dibuang
out = img.copy()
cv2.polylines(out, [hull.astype(np.int32)], True, (255, 128, 0), 2)
for b in kept:
    cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 2)
for b in removed:
    cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
dst = Path(img_path).with_name(Path(img_path).stem + "_oval.jpg")
cv2.imwrite(str(dst), out)
print(f"{Path(img_path).name}: YOLO {len(boxes)} box | dipertahankan {len(kept)} | dibuang {len(removed)}")
print("Tersimpan:", dst)
