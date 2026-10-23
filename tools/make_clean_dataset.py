"""
make_clean_dataset.py -- one script: current docker_context data  ->  clean, leak-free dataset folder.

Rules (fixed, printed at the end):
  1. start from docker_context/splits/{train,val,test}.csv (the pairs the models were trained on)
  2. drop rows tagged "real" whose image is not a camera photo (.jpg/.jpeg)       [25 mis-tagged .png]
  3. drop every image of size --exclude_size (default 608x440: masks still have the old axis bug)
  4. GROUP images that must stay together: identical files (md5), and for real photos also
     near-identical shots (32x32 thumbnail RMS <= --near_thr; 0 = off)
  5. re-split by GROUP (never one group in two splits), keeping the real/synthetic ratios of the current split
  6. AUDIT (stops with an error if anything fails), then write the folder.

Run from the project folder:
    python make_clean_dataset.py --dry_run          # everything except copying images; prints + writes the report
    python make_clean_dataset.py                    # also copies images/masks into clean_dataset/
Output: clean_dataset/data/images/*  clean_dataset/splits/*.csv  clean_dataset/splits_realonly/*.csv
        clean_dataset/MANIFEST.csv  clean_dataset/AUDIT_REPORT.txt
CSV paths are relative to clean_dataset/ with forward slashes (same layout as docker_context).
"""
import argparse, hashlib, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
ap.add_argument("--out", type=Path, default=Path("clean_dataset"))
ap.add_argument("--exclude_size", default="608x440")
ap.add_argument("--near_thr", type=float, default=2.0)
ap.add_argument("--decon_thr", type=float, default=0.0,
                help="after the split: DELETE real TRAIN photos whose thumbnail RMS distance to any real val/test photo is <= this (0 = off; the table is printed either way)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dry_run", action="store_true")
a = ap.parse_args()
ctx, out = a.context_dir, a.out
LOG = []
def say(*x):
    s = " ".join(str(i) for i in x); print(s); LOG.append(s)

# ---- 1. load ----
df = pd.concat([pd.read_csv(ctx / "splits" / f"{s}.csv").assign(old_split=s) for s in ["train", "val", "test"]], ignore_index=True)
say(f"start: {len(df)} pairs  (real {int((df.source=='real').sum())}, synthetic {int((df.source!='real').sum())})")
df["real"] = df.source == "real"
df["ext"] = df.image_path.str.lower().str.extract(r"(\.[a-z0-9]+)$")[0]
df["size"] = ["x".join(map(str, Image.open(ctx / p).size)) for p in df.image_path]

# ---- 2./3. drop ----
bad_tag = df.real & ~df.ext.isin([".jpg", ".jpeg"])
bad_size = df["size"] == a.exclude_size
say(f"drop mis-tagged real non-jpg: {int(bad_tag.sum())}")
say(f"drop size {a.exclude_size}: {int(bad_size.sum())}  (not counting overlap with the rule above)")
df = df[~bad_tag & ~bad_size].reset_index(drop=True)
n = len(df)
say(f"kept: {n} pairs  (real {int(df.real.sum())}, synthetic {int((~df.real).sum())})")

# ---- 4. groups ----
df["md5"] = [hashlib.md5((ctx / p).read_bytes()).hexdigest() for p in df.image_path]
I, J = [], []
first = {}
for i, h in enumerate(df.md5):
    if h in first: I.append(first[h]); J.append(i)
    else: first[h] = i
n_exact = len(I)
ridx = np.flatnonzero(df.real.to_numpy())
X = np.zeros((len(ridx), 1024), np.float32)
for k, i in enumerate(ridx):
    im = Image.open(ctx / df.image_path[i]); im.draft("L", (128, 128))
    X[k] = np.asarray(im.convert("L").resize((32, 32), Image.BOX), np.float32).ravel()
sq = (X ** 2).sum(1)
if a.near_thr > 0:
    for s in range(0, len(ridx), 1000):
        d2 = sq[s:s+1000, None] + sq[None, :] - 2 * X[s:s+1000] @ X.T
        rms = np.sqrt(np.maximum(d2, 0) / 1024)
        ii, jj = np.nonzero(rms <= a.near_thr); ii = ii + s; k = jj > ii
        I += list(ridx[ii[k]]); J += list(ridx[jj[k]])
g = connected_components(coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n)), directed=False)[1] if I else np.arange(n)
df["group"] = g
gs = df.groupby("group").size()
say(f"groups: {len(gs)}   exact-duplicate links: {n_exact}   largest group: {gs.max()} images")
if gs.max() > max(0.01 * n, 20):
    sys.exit(f"STOP: a group of {gs.max()} images is too large (threshold too loose?). Try a smaller --near_thr or 0.")

# ---- 5. split by group ----
rng = np.random.default_rng(a.seed)
df["split"] = ""
for is_real in [True, False]:
    m = (df.real == is_real).to_numpy()
    tot = {s: int(((df.old_split == s) & m).sum()) for s in ["train", "val", "test"]}
    N = sum(tot.values()); cur = {s: 0 for s in tot}
    sizes = df[m].groupby("group").size()
    order = sizes.sample(frac=1, random_state=a.seed).sort_values(ascending=False, kind="stable")
    for gid, sz in order.items():
        best = max(tot, key=lambda s: (tot[s] - cur[s]) / max(tot[s], 1))
        df.loc[(df.group == gid).to_numpy() & m, "split"] = best; cur[best] += sz

# ---- 5b. train photos that look like a val/test photo ----
spl = df.split.to_numpy()[ridx]
trp, evp = np.flatnonzero(spl == "train"), np.flatnonzero((spl == "val") | (spl == "test"))
dmin = np.zeros(len(trp), np.float32)
for s0 in range(0, len(trp), 1000):
    idx = trp[s0:s0 + 1000]
    d2 = sq[idx, None] + sq[None, evp] - 2 * X[idx] @ X[evp].T
    dmin[s0:s0 + 1000] = np.sqrt(np.maximum(d2, 0).min(1) / 1024)
say("\nreal TRAIN photos with a look-alike in val/test (thumbnail RMS distance), i.e. what --decon_thr would delete:")
for T in [2, 4, 6, 8, 10]:
    say(f"   RMS <= {T:>2}: {int((dmin <= T).sum()):>5} of {len(trp)} real train photos ({100*(dmin<=T).mean():.1f}%)")
if a.decon_thr > 0:
    drop = df.index[ridx[trp[dmin <= a.decon_thr]]]
    say(f"DELETING {len(drop)} real train photos (look-alike within RMS {a.decon_thr} of a val/test photo)")
    df = df.drop(index=drop)
    ridx_keep = np.flatnonzero(df.real.to_numpy()); n = len(df)

# ---- 6. audit ----
problems = []
for s1 in ["train", "val", "test"]:
    for s2 in ["train", "val", "test"]:
        if s1 < s2 and set(df.md5[df.split == s1]) & set(df.md5[df.split == s2]): problems.append(f"identical photo in {s1} and {s2}")
if (df.groupby("group").split.nunique() > 1).any(): problems.append("a group spans several splits")
if (df.real & ~df.ext.isin([".jpg", ".jpeg"])).any(): problems.append("real row that is not a photo")
if (df["size"] == a.exclude_size).any(): problems.append("excluded size still present")
bad_masks = 0
for r in df.itertuples():
    m = Image.open(ctx / r.mask_path)
    if m.size != Image.open(ctx / r.image_path).size or np.asarray(m).max() == 0: bad_masks += 1
if bad_masks: problems.append(f"{bad_masks} masks empty or different size from the image")
say("\nAUDIT:", "FAILED" if problems else "all checks passed")
for p in problems: say("  PROBLEM:", p)
say("\nnew split sizes:")
say(pd.crosstab(df.real.map({True: "real", False: "synthetic"}), df.split)[["train", "val", "test"]].to_string())
say("\nreal photos by size:"); say(pd.crosstab(df[df.real]["size"], df[df.real].split)[["train", "val", "test"]].to_string())
say(f"\nrules applied: drop mis-tagged .png, drop {a.exclude_size}, group exact duplicates"
    + (f" + near-duplicates real (RMS<={a.near_thr})" if a.near_thr > 0 else "") + ", split by group" + (f", delete real train photos within RMS {a.decon_thr} of a val/test photo" if a.decon_thr > 0 else ""))
if problems: out.mkdir(parents=True, exist_ok=True); (out / "AUDIT_REPORT.txt").write_text("\n".join(LOG), encoding="utf-8"); sys.exit("audit failed - nothing written")

# ---- write ----
(out / "splits").mkdir(parents=True, exist_ok=True); (out / "splits_realonly").mkdir(exist_ok=True)
(out / "data" / "images").mkdir(parents=True, exist_ok=True)
newimg, newmask = [], []
for s in ["train", "val", "test"]:
    for k, i in enumerate(df.index[df.split == s]):
        r = df.loc[i]; stem = f"{s}_{k:06d}"
        newimg.append(f"data/images/{stem}{r.ext}"); newmask.append(f"data/images/{stem}_mask.png"); df.loc[i, "_k"] = len(newimg) - 1
order_idx = [i for s in ["train", "val", "test"] for i in df.index[df.split == s]]
df.loc[order_idx, "new_image"] = newimg; df.loc[order_idx, "new_mask"] = newmask
if not a.dry_run:
    for k, i in enumerate(order_idx):
        shutil.copy2(ctx / df.loc[i, "image_path"], out / df.loc[i, "new_image"])
        shutil.copy2(ctx / df.loc[i, "mask_path"], out / df.loc[i, "new_mask"])
        if k % 3000 == 0: print(f"  copied {k}/{len(order_idx)}", flush=True)
for s in ["train", "val", "test"]:
    p = df[df.split == s]
    o = pd.DataFrame({"image_path": p.new_image, "mask_path": p.new_mask, "source": p.source})
    o.to_csv(out / "splits" / f"{s}.csv", index=False); o[o.source == "real"].to_csv(out / "splits_realonly" / f"{s}.csv", index=False)
df[["split", "new_image", "new_mask", "source", "size", "md5", "group", "image_path", "mask_path"]].rename(
    columns={"image_path": "old_image", "mask_path": "old_mask"}).to_csv(out / "MANIFEST.csv", index=False)
(out / "AUDIT_REPORT.txt").write_text("\n".join(LOG), encoding="utf-8")
say(f"\nwrote {out}  ({'CSV only, images NOT copied (dry run)' if a.dry_run else 'images copied'})")
