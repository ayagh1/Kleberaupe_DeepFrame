"""
check_sequence.py -- do the numbers in the ORIGINAL file names follow capture order?
If yes, neighbouring numbers are near-identical shots, and a block split by number is a sound way to split.

For every real photo in clean_dataset it finds its original name (via MANIFEST.csv and
docker_context/diagnose/compare_masks.csv), splits it into series + number, and compares
  - thumbnail difference (RMS) between photos with ADJACENT numbers, with
  - thumbnail difference between RANDOM photos of the same series.
If adjacent << random, the numbering is capture order.

    python check_sequence.py
Needs: clean_dataset/MANIFEST.csv, clean_dataset/diagnose/thumbs32.npz (from regroup_splits.py --report_only),
       docker_context/diagnose/compare_masks.csv (from compare_masks_to_json.py).
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--clean_dir", type=Path, default=Path("clean_dataset"))
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
a = ap.parse_args()
man = pd.read_csv(a.clean_dir / "MANIFEST.csv")
cm = pd.read_csv(a.context_dir / "diagnose" / "compare_masks.csv")[["image_path", "matched"]]
z = np.load(a.clean_dir / "diagnose" / "thumbs32.npz", allow_pickle=True)
X, paths = z["X"], list(z["paths"]); where = {p: i for i, p in enumerate(paths)}
d = man[man.source == "real"].merge(cm, left_on="old_image", right_on="image_path", how="left")
d["row"] = d.new_image.map(where)
d = d[d.row.notna() & d.matched.notna()].copy()
name = d.matched.str.replace("\\", "/").str.split("/").str[-1].str.replace(r"\.[A-Za-z0-9]+$", "", regex=True)
folder = d.matched.str.replace("\\", "/").str.split("/").str[0]
num = name.str.extract(r"(\d+)\)?$")[0]
d["series"] = folder + " | " + name.str.replace(r"[\s_]*\(?\d+\)?$", "", regex=True)
d["num"] = pd.to_numeric(num, errors="coerce")
print(f"{len(d)} real photos with an original name; with a trailing number: {int(d.num.notna().sum())}\n")
rng = np.random.default_rng(0)
def rms(i, j): return float(np.sqrt(((X[i] - X[j]) ** 2).mean()))
rows = []
for s, g in d.groupby("series"):
    gn = g.dropna(subset=["num"]).sort_values("num")
    r = dict(series=s, n=len(g), numbered=len(gn), first=gn.num.min() if len(gn) else np.nan, last=gn.num.max() if len(gn) else np.nan)
    if len(gn) >= 20:
        rr = gn.row.astype(int).to_numpy()
        adj = np.array([rms(rr[k], rr[k + 1]) for k in range(len(rr) - 1)])
        a_, b_ = rng.integers(0, len(rr), 1500), rng.integers(0, len(rr), 1500)
        rnd = np.array([rms(rr[i], rr[j]) for i, j in zip(a_, b_) if i != j])
        r.update(adjacent_median=round(float(np.median(adj)), 1), random_median=round(float(np.median(rnd)), 1), adjacent_le4_pct=round(100 * float((adj <= 4).mean()), 1))
    rows.append(r)
t = pd.DataFrame(rows).sort_values("n", ascending=False)
pd.set_option("display.width", 200); print(t.to_string(index=False))
print("\nadjacent_median far below random_median (and many adjacent <= 4)  =>  numbering follows capture order.")
