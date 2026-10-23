"""
check_pairing.py -- finds image/mask pairs where the mask does not belong to the image
(e.g. a real-photo mask on a synthetic image).

Two independent tests, over every row of docker_context/<splits_dir>/{train,val,test}.csv:
  1. SAME MASK, DIFFERENT IMAGE: identical mask files used by several images
     (a mask reused across images, especially across real/synthetic, is almost surely a wrong pairing).
  2. EDGE ALIGNMENT SCORE: a correct mask has its outline on image edges.
     score = mean gradient on the mask outline / mean gradient over the whole image.
     ~1 or below = outline lies on nothing = suspicious. (Heuristic: sort + LOOK, don't trust blindly.)

Run:  python check_pairing.py [--splits_dir splits_clean] [--show test:20]
Output (docker_context/diagnose/): pairing_report.csv (sorted worst first),
        pairing_worst.png (24 worst pairs, outline in red), pairing_show.png (rows from --show)
"""
import argparse, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
ap.add_argument("--splits_dir", default="splits")
ap.add_argument("--show", nargs="*", default=[], help="e.g. test:20 test:21 (split:row, 0-based row in the CSV)")
a = ap.parse_args()
ctx = a.context_dir; out = ctx / "diagnose"; out.mkdir(exist_ok=True)

df = pd.concat([pd.read_csv(ctx / a.splits_dir / f"{s}.csv").assign(split=s, row=lambda d: np.arange(len(d)))
                for s in ["train", "val", "test"]], ignore_index=True)
n = len(df); print(f"{n} pairs")

def outline_and_score(ip, mp):
    g = np.asarray(Image.open(ip).convert("L"), np.float32)
    m = np.asarray(Image.open(mp).convert("L")) > 0
    if m.shape != g.shape or not m.any(): return np.nan, None
    gy, gx = np.gradient(ndi.gaussian_filter(g, 1.0)); mag = np.hypot(gx, gy)
    edge = m & ~ndi.binary_erosion(m, iterations=2)
    return float(mag[edge].mean() / (mag.mean() + 1e-6)), edge

mmd5, score = [], []
for i, r in enumerate(df.itertuples()):
    mp = ctx / r.mask_path
    mmd5.append(hashlib.md5(mp.read_bytes()).hexdigest())
    score.append(outline_and_score(ctx / r.image_path, mp)[0])
    if i % 3000 == 0: print(f"  {i}/{n}", flush=True)
df["mask_md5"] = mmd5; df["edge_score"] = score
df["is_real"] = df.source == "real"

# ---- test 1: same mask used by several images ----
g = df.groupby("mask_md5")
df["mask_used_by"] = g["image_path"].transform("count")
df["mask_shared_real_and_synth"] = g["is_real"].transform(lambda s: s.nunique() > 1)
shared = df[df.mask_used_by > 1]
print(f"\n[1] masks used by more than one image: {shared.mask_md5.nunique()} masks, {len(shared)} pairs")
print(f"    ...of which shared between a REAL and a SYNTHETIC image: {int(df.mask_shared_real_and_synth.sum())} pairs")
print(shared.groupby(["split", "source"]).size().to_string() if len(shared) else "    none")

# ---- test 2: edge alignment ----
print("\n[2] edge alignment score (higher = outline sits on image edges)")
for src, gg in df.groupby(df.is_real.map({True: "real", False: "synthetic"})):
    q = gg.edge_score.quantile([.01, .05, .25, .5]).round(2).tolist()
    print(f"    {src:<9} n={len(gg):>5}  1%/5%/25%/median = {q}")
low = df.edge_score < df[df.is_real].edge_score.quantile(0.05)
print(f"    pairs below the real-photo 5% quantile: {int(low.sum())}  (test: {int((low & (df.split=='test')).sum())})")

df.sort_values("edge_score").to_csv(out / "pairing_report.csv", index=False)

def tile(r, label):
    im = np.array(Image.open(ctx / r.image_path).convert("RGB"))
    _, edge = outline_and_score(ctx / r.image_path, ctx / r.mask_path)
    if edge is not None: im[ndi.binary_dilation(edge, iterations=1)] = (255, 0, 0)
    t = Image.fromarray(im).resize((320, 240)); ImageDraw.Draw(t).text((4, 4), label, fill=(255, 255, 0)); return t
def sheet(rows, labels, path, cols=4):
    tiles = [tile(r, l) for r, l in zip(rows, labels)]
    S = Image.new("RGB", (cols * 320, ((len(tiles) + cols - 1) // cols) * 240))
    for i, t in enumerate(tiles): S.paste(t, ((i % cols) * 320, (i // cols) * 240))
    S.save(path)
w = df.sort_values("edge_score").head(24)
sheet(list(w.itertuples()), [f"{r.split}:{r.row} {r.source} s={r.edge_score:.2f}" for r in w.itertuples()], out / "pairing_worst.png")
print("\nwrote pairing_worst.png (24 lowest scores) and pairing_report.csv")
if a.show:
    rows = []
    for s in a.show:
        sp, k = s.split(":"); rows.append(df[(df.split == sp) & (df.row == int(k))].iloc[0])
    sheet([type("R", (), r.to_dict())() for r in rows], [f"{r.split}:{r.row} {r.source} s={r.edge_score:.2f} used_by={r.mask_used_by}" for r in rows], out / "pairing_show.png", cols=min(4, len(rows)))
    print("wrote pairing_show.png")
