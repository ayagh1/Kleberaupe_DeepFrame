"""
diagnose_data.py -- checks Philipp's two new claims.
  A) masks of 608x440 images: are x/y swapped?  -> overlays grouped by image size
  B) test images that also appear in train       -> exact (md5) and near-duplicate (dHash) matches

Run from the project folder:
    python diagnose_data.py --context_dir docker_context [--orig_splits splits]
Writes (inside docker_context/diagnose/):
    size_table.csv, size_<WxH>.png (overlay montages), leak_report.csv, leak_pairs.png
Needs: pandas, numpy, pillow (already installed).
"""
import argparse, hashlib, random
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
ap.add_argument("--splits_dir", default="splits", help="folder inside context_dir with train/val/test.csv")
ap.add_argument("--orig_splits", type=Path, default=None, help="optional: original project splits folder (original file names)")
ap.add_argument("--n", type=int, default=6, help="overlay samples per size group")
a = ap.parse_args()
ctx = a.context_dir
out = ctx / "diagnose"; out.mkdir(exist_ok=True)
random.seed(0)

dfs = {s: pd.read_csv(ctx / a.splits_dir / f"{s}.csv") for s in ["train", "val", "test"]}
for s, d in dfs.items(): d["split"] = s
df = pd.concat(dfs.values(), ignore_index=True)

# ---------- A) size groups ----------
print("== A) image / mask sizes ==")
iw, ih, mw, mh = [], [], [], []
for r in df.itertuples():
    w, h = Image.open(ctx / r.image_path).size
    w2, h2 = Image.open(ctx / r.mask_path).size
    iw.append(w); ih.append(h); mw.append(w2); mh.append(h2)
df["img_size"] = [f"{w}x{h}" for w, h in zip(iw, ih)]
df["mask_size"] = [f"{w}x{h}" for w, h in zip(mw, mh)]
df["ext"] = df["image_path"].str.lower().str.extract(r"(\.[a-z0-9]+)$")[0]
tab = df.groupby(["img_size", "mask_size", "source", "ext", "split"]).size().unstack("split", fill_value=0)
print(tab.to_string())
tab.to_csv(out / "size_table.csv")

def overlay(ip, mp):
    im = np.array(Image.open(ip).convert("RGB")); m = np.array(Image.open(mp).convert("L")) > 0
    if m.shape != im.shape[:2]: return Image.fromarray(im)
    im[m] = (0.45 * im[m] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
    return Image.fromarray(im)

for size, g in df.groupby("img_size"):
    pick = g.sample(min(a.n, len(g)), random_state=0)
    tiles = []
    for r in pick.itertuples():
        t = overlay(ctx / r.image_path, ctx / r.mask_path).resize((320, 240))
        ImageDraw.Draw(t).text((4, 4), f"{r.source} {r.split}", fill=(255, 255, 0))
        tiles.append(t)
    cols = 3; rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 320, rows * 240))
    for i, t in enumerate(tiles): sheet.paste(t, ((i % cols) * 320, (i // cols) * 240))
    sheet.save(out / f"size_{size}.png")
    print(f"  wrote size_{size}.png ({len(g)} pairs in this size group)")

# ---------- B) leakage ----------
print("\n== B) test/val images that also occur in train ==")
def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()
def dhash(p):
    g = Image.open(p).convert("L").resize((9, 8), Image.BILINEAR)
    a_ = np.asarray(g, dtype=np.int16)
    bits = (a_[:, 1:] > a_[:, :-1]).flatten()
    return np.packbits(bits).view(np.uint64)[0]
df["md5"] = [md5(ctx / p) for p in df["image_path"]]
df["dh"] = np.array([dhash(ctx / p) for p in df["image_path"]], dtype=np.uint64)
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
tr = df[df.split == "train"].reset_index(drop=True)
trh = tr["dh"].to_numpy(dtype=np.uint64)
trmd5 = set(tr["md5"])
rows_out = []
for s in ["val", "test"]:
    q = df[df.split == s].reset_index(drop=True)
    best_d, best_i = [], []
    for h in q["dh"].to_numpy(dtype=np.uint64):
        x = np.bitwise_xor(trh, h).view(np.uint8).reshape(-1, 8)
        d = POP[x].sum(axis=1)
        i = int(d.argmin()); best_d.append(int(d[i])); best_i.append(i)
    q["nn_dist"] = best_d; q["nn_train"] = [tr.loc[i, "image_path"] for i in best_i]
    q["exact_in_train"] = q["md5"].isin(trmd5)
    n = len(q)
    print(f"{s}: {n} images | identical file in train: {q.exact_in_train.mean()*100:.1f}% | "
          f"dHash dist<=2: {(q.nn_dist<=2).mean()*100:.1f}% | <=5: {(q.nn_dist<=5).mean()*100:.1f}%")
    for src, gq in q.groupby("source"):
        print(f"    {src:<10} n={len(gq):>5}  dist<=2: {(gq.nn_dist<=2).mean()*100:5.1f}%  <=5: {(gq.nn_dist<=5).mean()*100:5.1f}%")
    q["split"] = s
    rows_out.append(q[["split", "image_path", "source", "img_size", "exact_in_train", "nn_dist", "nn_train"]])
rep = pd.concat(rows_out); rep.to_csv(out / "leak_report.csv", index=False)

t = rep[rep.split == "test"].sort_values("nn_dist").head(6)
sheet = Image.new("RGB", (640, 240 * len(t)))
for k, r in enumerate(t.itertuples()):
    sheet.paste(Image.open(ctx / r.image_path).convert("RGB").resize((320, 240)), (0, 240 * k))
    sheet.paste(Image.open(ctx / r.nn_train).convert("RGB").resize((320, 240)), (320, 240 * k))
sheet.save(out / "leak_pairs.png")
print("\nleak_pairs.png: left = test image, right = its closest train image (should NOT look like the same shot).")

# ---------- optional: original file names ----------
if a.orig_splits:
    print("\n== original file names shared between train and test ==")
    o = {s: pd.read_csv(a.orig_splits / f"{s}.csv") for s in ["train", "test"]}
    col = "image_path" if "image_path" in o["train"].columns else o["train"].columns[0]
    nm = {s: set(Path(str(p)).name.lower() for p in o[s][col]) for s in o}
    both = nm["train"] & nm["test"]
    print(f"{len(both)} file names occur in both train and test ({len(both)/len(nm['test'])*100:.1f}% of test)")
print(f"\nAll outputs are in {out}")
