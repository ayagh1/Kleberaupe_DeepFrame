"""
dup_report.py -- the exact-duplicate photos found by inventory_project.py: what are they?
Reads <inventory>/images.csv and the JSON files next to the photos, and prints:
  - how many duplicate groups, how big, in which folders
  - for each group: do the copies carry the SAME annotation or different ones?
  - 12 example file-name pairs (to see the naming pattern)
  - how many JSON files can be read (utf-8-sig tolerant) and what the unreadable ones fail with
Run from the project folder:
    python dup_report.py --root "C:\\Hiwi\\DatasetOriginal\\Kleberaupe_DeepFrame" --inventory inventory_original
Writes <inventory>/dup_groups.csv. Changes nothing else.
"""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--inventory", type=Path, default=Path("inventory_original"))
a = ap.parse_args()

def triples(o):
    if isinstance(o, dict):
        if "Data" in o and isinstance(o["Data"], list):
            for t in o["Data"]:
                if isinstance(t, (list, tuple)) and len(t) == 3: yield tuple(int(v) for v in t)
        for k, v in o.items():
            if k != "Data": yield from triples(v)
    elif isinstance(o, list):
        for v in o: yield from triples(v)

def load(p):
    raw = p.read_bytes()
    try: return json.loads(raw.decode("utf-8-sig")), "ok"
    except UnicodeDecodeError:
        return json.loads(raw.decode("latin-1")), "ok(latin-1)"

# ---- JSON readability over the whole inventory ----
js = pd.read_csv(a.inventory / "jsons.csv")
stat = Counter(); errs = Counter()
for p in js["path"]:
    try: _, how = load(a.root / p); stat[how] += 1
    except Exception as e: stat["FAILED"] += 1; errs[type(e).__name__ + ": " + str(e)[:60]] += 1
print("JSON files:", dict(stat))
for e, c in errs.most_common(5): print(f"   {c:>5} x {e}")

# ---- duplicate groups ----
im = pd.read_csv(a.inventory / "images.csv")
ph = im[~im.mask_like]
dup = ph[ph.duplicated("md5", keep=False)].copy()
print(f"\nduplicate contents: {dup.md5.nunique()} groups, {len(dup)} files; group sizes: {dict(Counter(dup.groupby('md5').size()))}")
def fp(row):
    jp = a.root / row["dir"] / (Path(row["path"]).stem + ".json")
    if not jp.exists(): return "NO_JSON"
    try:
        d, _ = load(jp); t = sorted(triples(d.get("Segmentation", d) if isinstance(d, dict) else d))
        return hashlib.md5(repr(t).encode()).hexdigest()[:12]
    except Exception: return "UNREADABLE"
dup["ann"] = dup.apply(fp, axis=1)
rows = []
for h, g in dup.groupby("md5"):
    anns = list(g.ann)
    kind = ("no_json/unreadable" if any(x in ("NO_JSON", "UNREADABLE") for x in anns)
            else "same_annotation" if len(set(anns)) == 1 else "DIFFERENT_annotation")
    rows.append(dict(md5=h, n=len(g), kind=kind, files=" | ".join(g.path), folders=" | ".join(sorted(set(g.top)))))
r = pd.DataFrame(rows); r.to_csv(a.inventory / "dup_groups.csv", index=False)
print("\nannotation of the copies:"); print(r.kind.value_counts().to_string())
print("\nexample duplicate groups:")
for x in r.head(12).itertuples(): print(f"  [{x.kind}] {x.files}")
print(f"\nwrote {a.inventory / 'dup_groups.csv'}")
