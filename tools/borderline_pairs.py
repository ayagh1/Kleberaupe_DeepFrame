"""
borderline_pairs.py -- are look-alikes just beyond the grouping threshold the SAME SHOT or just a similar scene?
Shows REAL test images next to their closest TRAIN image, only where the thumbnail RMS is between --lo and --hi.
Uses the fingerprint cache written by regroup_splits.py (clean_dataset/diagnose/thumbs32.npz).

    python borderline_pairs.py --context_dir clean_dataset
Writes <context_dir>/diagnose/borderline_pairs.png : each row = TEST image (left) | closest TRAIN image (right), with the RMS.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("clean_dataset"))
ap.add_argument("--splits_dir", default="splits")
ap.add_argument("--lo", type=float, default=2.0); ap.add_argument("--hi", type=float, default=4.0)
ap.add_argument("--n", type=int, default=10)
a = ap.parse_args()
ctx = a.context_dir; z = np.load(ctx / "diagnose" / "thumbs32.npz", allow_pickle=True)
X, paths = z["X"], list(z["paths"])
df = pd.concat([pd.read_csv(ctx / a.splits_dir / f"{s}.csv").assign(split=s) for s in ["train", "val", "test"]], ignore_index=True)
assert list(df.image_path) == paths, "cache does not match the splits - rerun regroup_splits.py --report_only"
sq = (X ** 2).sum(1)
tr = np.flatnonzero((df.split == "train").to_numpy()); te = np.flatnonzero(((df.split == "test") & (df.source == "real")).to_numpy())
rows = []
for s in range(0, len(te), 500):
    idx = te[s:s+500]
    d2 = sq[idx, None] + sq[None, tr] - 2 * X[idx] @ X[tr].T
    rms = np.sqrt(np.maximum(d2, 0) / 1024); j = rms.argmin(1)
    for i, jj, r in zip(idx, j, rms[np.arange(len(idx)), j]): rows.append((i, tr[jj], float(r)))
r = pd.DataFrame(rows, columns=["test", "train", "rms"])
b = r[(r.rms > a.lo) & (r.rms <= a.hi)]
print(f"real test images: {len(r)}; closest train image at RMS<={a.lo}: {(r.rms<=a.lo).sum()}; in ({a.lo},{a.hi}]: {len(b)}; > {a.hi}: {(r.rms>a.hi).sum()}")
print("RMS of the closest train image, quantiles (5/25/50/75/95%):", r.rms.quantile([.05,.25,.5,.75,.95]).round(1).tolist())
if b.empty: raise SystemExit("no real test image has its closest train image in this RMS range - nothing to show")
b = b.sample(min(a.n, len(b)), random_state=0)
sheet = Image.new("RGB", (800, 300 * len(b)))
for k, x in enumerate(b.itertuples()):
    for c, idx in enumerate((x.test, x.train)):
        t = Image.open(ctx / df.image_path[idx]).convert("RGB").resize((400, 300))
        if c == 0: ImageDraw.Draw(t).text((6, 6), f"TEST  rms={x.rms:.1f}", fill=(255, 255, 0))
        else: ImageDraw.Draw(t).text((6, 6), "closest TRAIN", fill=(255, 255, 0))
        sheet.paste(t, (c * 400, k * 300))
sheet.save(ctx / "diagnose" / "borderline_pairs.png"); print("wrote", ctx / "diagnose" / "borderline_pairs.png")
