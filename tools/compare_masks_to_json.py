"""
compare_masks_to_json.py -- PROOF step: are the masks in docker_context what the corrected json_to_mask.py
produces from the original JSONs?  Changes nothing (only reads; works in a temp folder).

For every REAL pair in docker_context/splits it
  1. finds the original photo(s) under --project_root by content (md5) and the JSON next to each,
  2. runs your corrected json_to_mask.py once per original folder (no image copying),
  3. compares the fresh mask with the mask in docker_context (IoU; best over matching originals).
Output: per image-size group: how many masks are IDENTICAL / nearly identical / different.

    python compare_masks_to_json.py --project_root "C:\\Hiwi\\Kleberaupe_DeepFrame"
(--project_root = a folder that contains the original photos + JSONs, e.g. the working project or the
 reinstalled copy; try the working project first.)
Writes docker_context/diagnose/compare_masks.csv and compare_masks_worst.png (old vs new overlay).
"""
import argparse, hashlib, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
ap.add_argument("--project_root", type=Path, default=Path("."))
ap.add_argument("--json_to_mask", type=Path, default=Path("json_to_mask.py"))
a = ap.parse_args()
ctx, root = a.context_dir.resolve(), a.project_root.resolve()
diag = ctx / "diagnose"; diag.mkdir(exist_ok=True)
SKIP = {ctx.name, "output", "staging", "inventory", "inventory_original", "inventory_original2", "inventory_working",
        ".git", "__pycache__", "$RECYCLE.BIN", "handoff_for_iras_server"}
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

df = pd.concat([pd.read_csv(ctx / "splits" / f"{s}.csv").assign(split=s) for s in ["train", "val", "test"]], ignore_index=True)
df = df[df.source == "real"].reset_index(drop=True)
df["size"] = ["x".join(map(str, Image.open(ctx / p).size)) for p in df.image_path]
print(f"{len(df)} real pairs; indexing {root} ...")
by_len = {}
for dp, dn, fn in os.walk(root):
    dn[:] = [d for d in dn if d not in SKIP and not d.startswith("_stage")]
    for f in fn:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            q = Path(dp) / f; by_len.setdefault(q.stat().st_size, []).append(q)
cands, nomatch = [], 0
for r in df.itertuples():
    ip = ctx / r.image_path; h = md5(ip)
    m = [c for c in by_len.get(ip.stat().st_size, []) if md5(c) == h and c.with_suffix(".json").exists()]
    if not m: nomatch += 1
    cands.append(m)
df["cands"] = cands
print(f"original photo+JSON found for {len(df) - nomatch} of {len(df)}; not found: {nomatch}")

stage = root / "_stage_compare"; shutil.rmtree(stage, ignore_errors=True)
dirs = sorted({c.parent for m in cands for c in m}); outs = {}
for k, d in enumerate(dirs):
    o = stage / f"out_{k}"; o.mkdir(parents=True); outs[d] = o
    res = subprocess.run([sys.executable, str(a.json_to_mask), "--json_dir", str(d), "--image_dir", str(d), "--out_dir", str(o)], capture_output=True, text=True)
    print(f"  [{k+1}/{len(dirs)}] {d.name}: {len(list(o.glob('*.png')))} masks  {(res.stderr or '')[-120:].strip()}")

def fresh(c):
    for nm in (c.stem + "_mask.png", c.stem + ".png"):
        q = outs[c.parent] / nm
        if q.exists(): return np.asarray(Image.open(q).convert("L")) > 0
    return None
rows = []
for r in df.itertuples():
    old = np.asarray(Image.open(ctx / r.mask_path).convert("L")) > 0
    best, who = -1.0, ""
    for c in r.cands:
        new = fresh(c)
        if new is None or new.shape != old.shape: continue
        u = (old | new).sum(); v = (old & new).sum() / u if u else 1.0
        if v > best: best, who = v, str(c.relative_to(root))
    rows.append(dict(split=r.split, row=r.Index, image_path=r.image_path, size=r.size, iou=best if best >= 0 else np.nan, matched=who))
d = pd.DataFrame(rows); d.to_csv(diag / "compare_masks.csv", index=False)
d["verdict"] = np.select([d.iou.isna(), d.iou >= 0.999, d.iou >= 0.9], ["no comparison", "identical", "close"], "DIFFERENT")
print("\nold mask (in docker_context) vs fresh mask from the original JSON, REAL pairs:")
print(pd.crosstab(d["size"], d.verdict).to_string())
print("\n(identical = same mask; close = IoU 0.9-0.999 e.g. resampling; DIFFERENT = IoU < 0.9)")
w = d[d.verdict == "DIFFERENT"].sort_values("iou").head(12)
if len(w):
    tiles = []
    for r in w.itertuples():
        im = np.asarray(Image.open(ctx / r.image_path).convert("RGB")).copy()
        old = np.asarray(Image.open(ctx / df.loc[r.row, "mask_path"]).convert("L")) > 0
        c = [c for c in df.loc[r.row, "cands"] if str(c.relative_to(root)) == r.matched][0]
        new = fresh(c)
        for lab, m, col in (("OLD", old, (255, 0, 0)), ("NEW", new, (0, 255, 0))):
            t = im.copy(); t[m] = (0.45 * t[m] + 0.55 * np.array(col)).astype(np.uint8)
            T = Image.fromarray(t).resize((320, 240)); ImageDraw.Draw(T).text((4, 4), f"{lab} iou={r.iou:.2f}", fill=(255, 255, 0)); tiles.append(T)
    S = Image.new("RGB", (640, 240 * (len(tiles) // 2)))
    for i, t in enumerate(tiles): S.paste(t, ((i % 2) * 320, (i // 2) * 240))
    S.save(diag / "compare_masks_worst.png"); print("wrote", diag / "compare_masks_worst.png", "(left OLD red, right NEW green)")
shutil.rmtree(stage, ignore_errors=True)
