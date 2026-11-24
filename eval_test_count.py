from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from ultralytics import YOLO

DS = Path(r"C:\Users\Kenshinryu\Documents\nazla\skripsi\dataset")
SRC = DS / "acne04v2_yolo"
CSV = DS / "split_aligned.csv"
WEIGHTS = r"C:\Users\Kenshinryu\Documents\nazla\skripsi\acnecare\app\ml\weights\yolo\best_v2_s.pt"
CONF, IOU, IMGSZ = 0.20, 0.50, 1280   # conf dipilih dari val 117; JANGAN diubah di sini
# 6 gambar test yang identik dengan gambar train (audit near-duplicate, 0 bit)
DUP = {"levle0_123", "levle2_70", "levle1_135", "levle1_291", "levle2_150", "levle2_128"}

df = pd.read_csv(CSV)
test = [Path(f).stem for f in df[df.split == "test"].file]
print(f"test CSV: {len(test)} gambar | duplikat ditemukan di test: {len(DUP & set(test))}")
if len(test) != 125 or len(DUP & set(test)) != 6:
    print("PERINGATAN: angka tidak sesuai (harus 125 dan 6), cek split_aligned.csv dan daftar DUP")

def find(stem, kind, ext):
    hits = list((SRC / kind).glob(f"*/{stem}{ext}"))
    assert len(hits) == 1, f"{stem}: {len(hits)} file di {kind}"
    return hits[0]

model = YOLO(WEIGHTS)
n_pred, gt = [], []
for s in test:
    r = model.predict(str(find(s, "images", ".jpg")), imgsz=IMGSZ, conf=CONF, iou=IOU,
                      max_det=1000, verbose=False)[0]
    n_pred.append(len(r.boxes))
    gt.append(sum(1 for l in find(s, "labels", ".txt").read_text().splitlines() if l.strip()))
n_pred, gt = np.array(n_pred), np.array(gt)

out = pd.DataFrame({"file": test, "gt": gt, "pred": n_pred, "dup": [s in DUP for s in test]})
out.to_csv("hasil_test_hitungan_lesi.csv", index=False)

rng = np.random.default_rng(0)
def report(name, mask):
    n, g = n_pred[mask], gt[mask]
    err = n - g
    idx = rng.integers(0, len(g), size=(10000, len(g)))
    boots = np.abs(err[idx]).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(set=name, n=len(g), GT_mean=g.mean(), pred_mean=n.mean(),
                MAE=np.abs(err).mean(), MAE_CI95=f"[{lo:.2f}, {hi:.2f}]",
                RMSE=np.sqrt((err ** 2).mean()), bias=err.mean(),
                pearson=np.corrcoef(n, g)[0, 1], spearman=spearmanr(n, g)[0],
                dalam3=(np.abs(err) <= 3).mean())

all_ = np.ones(len(test), dtype=bool)
rows = [report("test 125", all_), report("test 119 (tanpa duplikat)", ~out.dup.values)]
print(f"conf={CONF} iou={IOU} imgsz={IMGSZ}")
print(pd.DataFrame(rows).round(3).to_string(index=False))
