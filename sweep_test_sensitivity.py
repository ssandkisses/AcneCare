from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from ultralytics import YOLO

DS = Path(r"C:\Users\Kenshinryu\Documents\nazla\skripsi\dataset")
SRC = DS / "acne04v2_yolo"
WEIGHTS = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\acnecare\app\ml\weights\yolo\best_v2_s.pt"
CONFS = [0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
CHOSEN = 0.20   # conf yang sudah ditentukan dari val; tabel ini hanya sensitivitas

df = pd.read_csv(DS / "split_aligned.csv")
test = [Path(f).stem for f in df[df.split == "test"].file]

def find(stem, kind, ext):
    hits = list((SRC / kind).glob(f"*/{stem}{ext}"))
    assert len(hits) == 1, f"{stem}: {len(hits)} file di {kind}"
    return hits[0]

model = YOLO(WEIGHTS)
scores, gt = [], []
for s in test:
    r = model.predict(str(find(s, "images", ".jpg")), imgsz=1280, conf=min(CONFS), iou=0.5,
                      max_det=1000, verbose=False)[0]
    scores.append(r.boxes.conf.cpu().numpy())
    gt.append(sum(1 for l in find(s, "labels", ".txt").read_text().splitlines() if l.strip()))
gt = np.array(gt)

rows = []
for c in CONFS:
    n = np.array([(x >= c).sum() for x in scores])
    rows.append(dict(conf=c, dipilih="<-" if c == CHOSEN else "", MAE=np.abs(n - gt).mean(),
                     bias=(n - gt).mean(), pearson=np.corrcoef(n, gt)[0, 1],
                     spearman=spearmanr(n, gt)[0], dalam3=(np.abs(n - gt) <= 3).mean()))
print(f"SENSITIVITAS di test (n={len(gt)}), conf terpilih dari val = {CHOSEN}")
print(pd.DataFrame(rows).round(3).to_string(index=False))

n = np.array([(x >= CHOSEN).sum() for x in scores])
q = pd.qcut(gt, 3, labels=["GT rendah", "GT sedang", "GT tinggi"])
g = pd.DataFrame({"bin": q, "gt": gt, "pred": n, "err": n - gt})
print(f"\nGalat per tingkat kepadatan lesi (conf {CHOSEN}):")
print(g.groupby("bin", observed=True).agg(n=("gt", "size"), gt_min=("gt", "min"), gt_max=("gt", "max"),
      MAE=("err", lambda e: e.abs().mean()), bias=("err", "mean")).round(2).to_string())
