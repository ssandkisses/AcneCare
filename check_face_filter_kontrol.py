from pathlib import Path
import cv2
from ultralytics import YOLO
from app.ml.face_filter import FaceOvalFilter

W = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\acnecare\app\ml\weights\yolo\best_v2_s.pt"
ROOT = Path(r"C:\Users\Kenshinryu\Documents\nazla\skripsi\dataset\kontrol\jerawat")
OUT = Path("diag_face_filter_kontrol"); OUT.mkdir(exist_ok=True)
SKIP = ("_oval", "_filter", "diagnosa", "perbandingan")   # keluaran skrip sebelumnya

model = YOLO(W)
flt = FaceOvalFilter(tol=0.16)
rows = []
for p in sorted(ROOT.rglob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"} or any(k in p.stem for k in SKIP):
        continue
    r = model.predict(str(p), imgsz=1280, conf=0.20, iou=0.5, max_det=1000, verbose=False)[0]
    boxes = [list(map(int, b)) for b in r.boxes.xyxy.tolist()]
    kept, removed, status = flt.apply(str(p), boxes)
    rows.append((p.name, status, len(boxes), len(removed)))
    if removed:
        img = cv2.imread(str(p))
        for b in kept:
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 200, 0), 2)
        for b in removed:
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 3)
        sc = 1400 / max(img.shape[:2])
        if sc < 1:
            img = cv2.resize(img, None, fx=sc, fy=sc)
        cv2.imwrite(str(OUT / f"{p.stem}_dibuang.jpg"), img)

print(f"{'file':30s} {'status':14s} box  dibuang")
for n, s, b, rm in rows:
    print(f"{n:30s} {s:14s} {b:3d}  {rm:3d}")
print(f"\n{len(rows)} foto | foto dengan box dibuang: {sum(1 for r in rows if r[3] > 0)} "
      f"| total box {sum(r[2] for r in rows)}, dibuang {sum(r[3] for r in rows)}")
