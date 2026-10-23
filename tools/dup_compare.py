"""
dup_compare.py -- the 850 duplicate photos carry different annotations. Are they two independent
annotations of the same object (good: they agree), or two different COORDINATE CONVENTIONS (bad)?

For each duplicate pair it renders both JSONs under both conventions
  R = [row, x0, x1]   (mask[row, x0..x1])        X = [x, y0, y1]   (mask[y0..y1, x])
and reports the IoU of the best combination. Needs inventory_original/dup_groups.csv (dup_report.py).

    python dup_compare.py --root "C:\\Hiwi\\DatasetOriginal\\Kleberaupe_DeepFrame" --inventory inventory_original
Writes <inventory>/dup_compare.csv. Changes nothing else.
"""
import argparse, json, re
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--inventory", type=Path, default=Path("inventory_original"))
a = ap.parse_args()

def load(p):
    raw = p.read_bytes()
    try: return json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError: return json.loads(raw.decode("latin-1"))
def triples(o):
    if isinstance(o, dict):
        if "Data" in o and isinstance(o["Data"], list):
            for t in o["Data"]:
                if isinstance(t, (list, tuple)) and len(t) == 3: yield tuple(int(v) for v in t)
        for k, v in o.items():
            if k != "Data": yield from triples(v)
    elif isinstance(o, list):
        for v in o: yield from triples(v)
def render(t, W, H, conv):
    m = np.zeros((H, W), bool)
    for u, v0, v1 in t:
        lo, hi = min(v0, v1), max(v0, v1)
        if conv == "R":
            if 0 <= u < H: m[u, max(lo, 0):min(hi, W - 1) + 1] = True
        else:
            if 0 <= u < W: m[max(lo, 0):min(hi, H - 1) + 1, u] = True
    return m
def iou(x, y):
    u = (x | y).sum(); return (x & y).sum() / u if u else 0.0
def prefix(p): return re.sub(r"[\s_]*\(?\d+\)?$", "", Path(p).stem)

g = pd.read_csv(a.inventory / "dup_groups.csv")
rows, errors = [], []
for r in g.itertuples():
    f = [x.strip() for x in r.files.split(" | ")]
    if len(f) != 2: continue
    try:
        W, H = Image.open(a.root / f[0]).size
        tA = list(triples(load((a.root / f[0]).with_suffix(".json"))))
        tB = list(triples(load((a.root / f[1]).with_suffix(".json"))))
    except Exception as e:
        errors.append((f[0], f[1], f"{type(e).__name__}: {str(e)[:70]}")); continue
    best = max(((round(iou(render(tA, W, H, ca), render(tB, W, H, cb)), 3), ca + cb == "RR", ca + cb) for ca in "RX" for cb in "RX"))
    best = (best[0], best[2])   # ties go to RR
    rr = iou(render(tA, W, H, "R"), render(tB, W, H, "R"))
    rows.append(dict(a=f[0], b=f[1], pa=prefix(f[0]), pb=prefix(f[1]), size=f"{W}x{H}", iou_RR=round(rr, 3), best_iou=round(best[0], 3), best_combo=best[1]))
d = pd.DataFrame(rows); d.to_csv(a.inventory / "dup_compare.csv", index=False)
ok = d
print(f"{len(ok)} duplicate pairs compared, {len(errors)} could not be compared")
for e in errors[:5]: print("   ERROR:", e)
if ok.empty: raise SystemExit("nothing to compare - check --root / the paths in dup_groups.csv")
print()
print("best-matching convention combination (first letter = copy A, second = copy B):")
print(ok.best_combo.value_counts().to_string())
print("\nIoU between the two annotations of the same photo, rendered as [row,x0,x1] both (RR):")
print(ok.iou_RR.describe().round(3).to_string())
print(f"   pairs with RR IoU < 0.5: {(ok.iou_RR < 0.5).sum()}   < 0.8: {(ok.iou_RR < 0.8).sum()}")
print("\nby name-prefix pair (n, median RR IoU):")
print(ok.groupby(["pa", "pb"]).iou_RR.agg(["size", "median"]).round(3).to_string())
