from pathlib import Path
import cv2, numpy as np, pandas as pd
from app.ml.face_filter import FaceOvalFilter

DS = Path(r"C:\Users\Kenshinryu\Documents\nazla\skripsi\dataset")
SRC = DS / "acne04v2_yolo"
TOLS = [0.04, 0.08, 0.12, 0.16, 0.20]
df = pd.read_csv(DS / "split_aligned.csv")
stems = [Path(f).stem for f in df[df.split == "val"].file]

flt = FaceOvalFilter(tol=1.0)   # dengan tol=1.0, nilai kedua dari _hull = lebar wajah (piksel)
data = {}
for s in stems:
    img_p = next((SRC / "images").glob(f"*/{s}.jpg"))
    lab_p = next((SRC / "labels").glob(f"*/{s}.txt"))
    img = cv2.imread(str(img_p)); h, w = img.shape[:2]
    hull, face_w, status = flt._hull(img)
    if status != "ok":
        continue
    cs = []
    for l in lab_p.read_text().splitlines():
        p = l.split()
        if len(p) >= 5:
            cs.append((float(p[1]) * w, float(p[2]) * h, float(p[3]) * w, float(p[4]) * h))
    d = np.array([cv2.pointPolygonTest(hull, (cx, cy), True) for cx, cy, _, _ in cs])
    data[s] = dict(img=img, hull=hull, face_w=face_w, d=d, cs=cs, p=img_p)

print(f"gambar status ok: {len(data)}")
rows = []
for t in TOLS:
    rem = tot = bad = 0
    for v in data.values():
        r = int((v["d"] < -t * v["face_w"]).sum()); n = len(v["d"])
        rem += r; tot += n; bad += int(r / max(n, 1) > 0.10)
    rows.append(dict(TOL=t, box_dibuang=rem, dari=tot, persen=round(100 * rem / tot, 2), gambar_gt10pct=bad))
print(pd.DataFrame(rows).to_string(index=False))

# Overlay 4 gambar terburuk pada TOL 0.04 (biru = garis wajah, hijau = dipertahankan, merah = dibuang)
out_dir = Path("diag_face_filter"); out_dir.mkdir(exist_ok=True)
worst = sorted(data, key=lambda s: -int((data[s]["d"] < -0.04 * data[s]["face_w"]).sum()))[:4]
for s in worst:
    v = data[s]; img = v["img"].copy()
    cv2.polylines(img, [v["hull"].astype(np.int32)], True, (255, 128, 0), 3)
    for (cx, cy, bw, bh), dd in zip(v["cs"], v["d"]):
        col = (0, 0, 255) if dd < -0.04 * v["face_w"] else (0, 200, 0)
        cv2.rectangle(img, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)), col, 3)
    sc = 1400 / max(img.shape[:2])
    if sc < 1: img = cv2.resize(img, None, fx=sc, fy=sc)
    cv2.imwrite(str(out_dir / f"{s}_tol004.jpg"), img)
print("Overlay tersimpan di:", out_dir.resolve(), "->", worst)
