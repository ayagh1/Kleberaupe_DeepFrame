"""Overlay sheets for each image size group (real, train and test) and for synthetic images.
Usage: python size_sheets.py --ctx clean_dataset
Writes sheet_<name>.png (mask outline in red)."""
import argparse, csv, os, random
import numpy as np
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser(); ap.add_argument("--ctx", default="clean_dataset"); ap.add_argument("--n", type=int, default=18)
a = ap.parse_args()
rows = []
for s in ("train", "val", "test"):
    with open(os.path.join(a.ctx, "splits", s + ".csv"), newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f): r["split"] = s; rows.append(r)
def size(r): return Image.open(os.path.join(a.ctx, r["image_path"])).size
groups = {}
for r in rows:
    if r["source"] == "real": groups.setdefault(("real", size(r), r["split"]), []).append(r)
    elif random.random() < 0.02: groups.setdefault(("synthetic", "all", r["split"]), []).append(r)
def sheet(items, name):
    random.seed(2); pick = random.sample(items, min(a.n, len(items)))
    T, C = 300, 6; R = (len(pick) + C - 1) // C
    S = Image.new("RGB", (C * T, R * T))
    for i, r in enumerate(pick):
        im = Image.open(os.path.join(a.ctx, r["image_path"])).convert("RGB")
        m = np.array(Image.open(os.path.join(a.ctx, r["mask_path"]))) > 0
        e = m & ~(np.roll(m,1,0) & np.roll(m,-1,0) & np.roll(m,1,1) & np.roll(m,-1,1))
        ar = np.array(im); ar[e] = (255, 0, 0)
        t = Image.fromarray(ar).resize((T, T)); ImageDraw.Draw(t).text((3, 3), os.path.basename(r["image_path"]), fill=(255, 255, 0))
        S.paste(t, ((i % C) * T, (i // C) * T))
    try: S.save(name)
    except OSError: S.save("x_" + name)
    print("wrote", name, len(pick), "of", len(items))
for (src, sz, sp), items in sorted(groups.items(), key=str):
    if src == "real" and sp == "val": continue
    sheet(items, f"sheet_{src}_{sz if sz=='all' else '%dx%d' % sz}_{sp}.png")
