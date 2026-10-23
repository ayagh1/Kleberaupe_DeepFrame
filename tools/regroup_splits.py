"""
regroup_splits.py -- measure train/val/test overlap and build a leak-free split.

Images are compared by content: exact md5, plus a 32x32 grayscale thumbnail
(RMS difference in grey levels, 0 = identical, ~2 = same shot, ~10+ = different).
Images closer than --thr are put in one GROUP; whole groups go to ONE split.

Step 1 (just measure, changes nothing):
    python regroup_splits.py --report_only
Step 2 (build the new split, e.g. with the threshold chosen from the table):
    python regroup_splits.py --thr 4
Input : docker_context/splits_clean/{train,val,test}.csv  (25 mis-tagged rows already removed)
Output: docker_context/splits_grouped/ and docker_context/splits_grouped_realonly/
        docker_context/diagnose/grouping_report.txt
Needs numpy, pandas, pillow, scipy (scipy comes with scikit-learn).
"""
import argparse, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
ap.add_argument("--in_splits", default="splits_clean")
ap.add_argument("--report_only", action="store_true")
ap.add_argument("--thr", type=float, default=4.0)
ap.add_argument("--max_thr", type=float, default=8.0, help="largest threshold evaluated")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
ctx = a.context_dir; diag = ctx / "diagnose"; diag.mkdir(exist_ok=True)
log = []
def say(*x):
    s = " ".join(str(i) for i in x); print(s); log.append(s)

df = pd.concat([pd.read_csv(ctx / a.in_splits / f"{s}.csv").assign(split=s) for s in ["train", "val", "test"]], ignore_index=True)
n = len(df); say(f"{n} images (train {sum(df.split=='train')}, val {sum(df.split=='val')}, test {sum(df.split=='test')})")

# ---- fingerprints (cached) ----
cache = diag / "thumbs32.npz"
if cache.exists() and list(np.load(cache, allow_pickle=True)["paths"]) == list(df.image_path):
    z = np.load(cache, allow_pickle=True); X, md5s = z["X"], list(z["md5"])
else:
    X = np.zeros((n, 1024), np.float32); md5s = []
    for i, p in enumerate(df.image_path):
        fp = ctx / p; md5s.append(hashlib.md5(fp.read_bytes()).hexdigest())
        im = Image.open(fp); im.draft("L", (128, 128))
        X[i] = np.asarray(im.convert("L").resize((32, 32), Image.BOX), np.float32).ravel()
        if i % 2000 == 0: print(f"  fingerprinting {i}/{n}", flush=True)
    np.savez(cache, X=X, md5=np.array(md5s), paths=np.array(list(df.image_path)))
df["md5"] = md5s

# ---- all pairs with RMS <= max_thr ----
sq = (X ** 2).sum(1); I, J, R = [], [], []
for s in range(0, n, 1000):
    d2 = sq[s:s+1000, None] + sq[None, :] - 2 * X[s:s+1000] @ X.T
    rms = np.sqrt(np.maximum(d2, 0) / 1024)
    ii, jj = np.nonzero(rms <= a.max_thr); ii = ii + s
    k = jj > ii; I.append(ii[k].astype(np.int32)); J.append(jj[k].astype(np.int32)); R.append(rms[ii[k] - s, jj[k]].astype(np.float32))
I, J, R = np.concatenate(I), np.concatenate(J), np.concatenate(R)
same_md5 = np.array(md5s)[I] == np.array(md5s)[J]
say(f"{len(I)} image pairs with RMS <= {a.max_thr}")

sp = df.split.to_numpy(); src = df.source.to_numpy()
def components(thr):
    k = (R <= thr) | same_md5
    g = coo_matrix((np.ones(k.sum()), (I[k], J[k])), shape=(n, n))
    return connected_components(g, directed=False)[1]

def leak_table(thr):
    k = ((R <= thr) | same_md5)
    a_, b_ = I[k], J[k]
    out = {}
    for tgt in ["val", "test"]:
        hit = np.zeros(n, bool)
        m = (sp[a_] == tgt) & (sp[b_] == "train"); hit[a_[m]] = True
        m = (sp[b_] == tgt) & (sp[a_] == "train"); hit[b_[m]] = True
        for s_ in ["real", "synthetic"]:
            sel = (sp == tgt) & (src == s_ if s_ == "real" else src != "real")
            out[(tgt, s_)] = 100 * hit[sel].mean()
    return out

say("\n== how many val/test images have a look-alike in TRAIN (current split) ==")
say(f"{'thr(RMS)':>8} {'groups':>7} {'biggest':>8} | {'test real':>9} {'test synth':>10} {'val real':>9} {'val synth':>10}")
for thr in [0, 1, 2, 4, 6, a.max_thr]:
    lab = components(thr); sizes = np.bincount(lab)
    t = leak_table(thr)
    say(f"{thr:>8} {len(sizes):>7} {sizes.max():>8} | {t[('test','real')]:>8.1f}% {t[('test','synthetic')]:>9.1f}% {t[('val','real')]:>8.1f}% {t[('val','synthetic')]:>9.1f}%")
say("(thr 0 = identical thumbnails; ~2 = same shot; a huge 'biggest' group means the threshold is too loose)")

if a.report_only:
    (diag / "grouping_report.txt").write_text("\n".join(log)); raise SystemExit

# ---- grouped re-split ----
lab = components(a.thr); df["group"] = lab
sizes = df.groupby("group").size()
say(f"\nthr={a.thr}: {len(sizes)} groups, biggest {sizes.max()} images")
rng = np.random.default_rng(a.seed)
new = np.empty(n, object)
for is_real in [True, False]:
    m = (df.source == "real") if is_real else (df.source != "real")
    tot = {s: int(((df.split == s) & m).sum()) for s in ["train", "val", "test"]}
    N = sum(tot.values()); tgt = {s: tot[s] / N for s in tot}; cur = {s: 0 for s in tot}
    gs = df[m].groupby("group").size().sample(frac=1, random_state=a.seed).sort_values(ascending=False, kind="stable")
    for g, sz in gs.items():
        best = max(tgt, key=lambda s: (tgt[s] * N - cur[s]) / (tgt[s] * N))
        new[(df.group == g).to_numpy() & m.to_numpy()] = best; cur[best] += sz
df["new_split"] = new
say("\nnew split sizes (real / synthetic):")
for s in ["train", "val", "test"]:
    say(f"  {s:<5} real {int(((df.new_split==s)&(df.source=='real')).sum()):>5}   synthetic {int(((df.new_split==s)&(df.source!='real')).sum()):>5}")
bad = 0
k = (R <= a.thr) | same_md5
bad = int((df.new_split.to_numpy()[I[k]] != df.new_split.to_numpy()[J[k]]).sum())
say(f"look-alike pairs (<= {a.thr}) that end up in different splits: {bad}  (must be 0)")
for name, sel in [("splits_grouped", slice(None)), ("splits_grouped_realonly", df.source == "real")]:
    d = ctx / name; d.mkdir(exist_ok=True)
    for s in ["train", "val", "test"]:
        part = df[(df.new_split == s)]; part = part[sel] if name.endswith("realonly") else part
        part[["image_path", "mask_path", "source"]].to_csv(d / f"{s}.csv", index=False)
say(f"\nwrote {ctx/'splits_grouped'} and {ctx/'splits_grouped_realonly'}")
(diag / "grouping_report.txt").write_text("\n".join(log))
