import sys
from pathlib import Path
import numpy as np
from ultralytics import YOLO

W = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\acnecare\app\ml\weights\yolo\best_v2_s.pt"
DS = Path(r"C:\Users\Kenshinryu\Documents\nazla\skripsi\dataset\acne04v2_yolo")
img = sys.argv[1]

# 1. Ukuran box di label v2 (fraksi luas gambar)
areas = []
for f in (DS / "labels").glob("*/*.txt"):
    for l in f.read_text().splitlines():
        p = l.split()
        if len(p) >= 5:
            areas.append(float(p[3]) * float(p[4]))
areas = np.array(areas)
p50, p90, p99 = np.percentile(areas, [50, 90, 99])
print(f"LABEL v2: {len(areas)} box | luas median {p50:.4f}, p90 {p90:.4f}, p99 {p99:.4f}, max {areas.max():.4f}")

# 2. Prediksi pada foto
r = YOLO(W).predict(img, imgsz=1280, conf=0.20, iou=0.5, max_det=1000, verbose=False)[0]
H, Wd = r.orig_shape
b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (H * Wd)
print(f"\nFOTO {Wd}x{H}: {len(b)} box | luas median {np.median(a):.4f}")
print("10 box terbesar (fraksi luas gambar, conf):")
for i in np.argsort(-a)[:10]:
    print(f"  {a[i]:.4f}  conf {c[i]:.2f}")
print(f"box dengan luas > p99 label: {int((a > p99).sum())}")

# 3. Box bersarang (>80% luas box kecil berada di dalam box lain)
nested = 0
for i in range(len(b)):
    for j in range(i + 1, len(b)):
        iw = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
        ih = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
        if iw > 0 and ih > 0:
            small = min((b[i, 2]-b[i, 0])*(b[i, 3]-b[i, 1]), (b[j, 2]-b[j, 0])*(b[j, 3]-b[j, 1]))
            if iw * ih / small > 0.8:
                nested += 1
print(f"pasangan box bersarang: {nested}")

out = Path(img).with_name("diagnosa_box.jpg")
import cv2
cv2.imwrite(str(out), r.plot(line_width=2))
print("Tersimpan (dengan conf per box):", out)
