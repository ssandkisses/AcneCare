from pathlib import Path
import cv2, pandas as pd
from app.ml.face_filter import FaceOvalFilter

DS = Path(r"C:\Users\Kenshinryu\Documents\nazla\skripsi\dataset")
SRC = DS / "acne04v2_yolo"
df = pd.read_csv(DS / "split_aligned.csv")
stems = [Path(f).stem for f in df[df.split == "val"].file]

flt = FaceOvalFilter()
rows = []
for s in stems:
    img_p = next((SRC / "images").glob(f"*/{s}.jpg"))
    lab_p = next((SRC / "labels").glob(f"*/{s}.txt"))
    h, w = cv2.imread(str(img_p)).shape[:2]
    boxes = []
    for l in lab_p.read_text().splitlines():
        p = l.split()
        if len(p) >= 5:
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            boxes.append([int((cx - bw / 2) * w), int((cy - bh / 2) * h),
                          int((cx + bw / 2) * w), int((cy + bh / 2) * h)])
    kept, removed, status = flt.apply(str(img_p), boxes)
    rows.append(dict(file=s, status=status, n=len(boxes), removed=len(removed)))

df_r = pd.DataFrame(rows)
df_r.to_csv("hasil_face_filter_val.csv", index=False)
print("Status Face Mesh (n gambar):")
print(df_r.status.value_counts().to_string())
ok = df_r[df_r.status == "ok"]
if len(ok):
    print(f"\nPada gambar status ok (n={len(ok)}): box label dibuang {ok.removed.sum()} dari {ok.n.sum()} "
          f"({100 * ok.removed.sum() / ok.n.sum():.1f}%)")
    print("Gambar dengan >10% box label dibuang:", int((ok.removed / ok.n.clip(lower=1) > 0.10).sum()))
    print(ok.sort_values("removed", ascending=False).head(8).to_string(index=False))
