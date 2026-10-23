"""
fix_608_masks.py -- regenerate the masks of one image-size group (default 608x440)
with the corrected json_to_mask.py, straight from the original JSON files.

Run from the project folder (C:\\Hiwi\\Kleberaupe_DeepFrame):
    python fix_608_masks.py --dry_run          # only report what it would do
    python fix_608_masks.py                     # do it

How it works (no assumption about file order):
 1. finds the docker_context pairs whose image has the target size,
 2. finds the ORIGINAL photo for each one by content (same bytes) somewhere under --project_root,
 3. finds <stem>.json next to the original photo (or anywhere under --project_root),
 4. runs your corrected json_to_mask.py on a staging folder,
 5. backs up the old docker_context masks to docker_context/masks_backup_<size>/
    and replaces them with the new ones,
 6. writes fix_<size>_check.png: left = OLD mask overlay, right = NEW mask overlay.
Nothing outside docker_context and the staging folder is modified.
"""
import argparse, hashlib, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
ap.add_argument("--project_root", type=Path, default=Path("."))
ap.add_argument("--json_to_mask", type=Path, default=Path("json_to_mask.py"))
ap.add_argument("--size", default="608x440")
ap.add_argument("--dry_run", action="store_true")
a = ap.parse_args()
ctx, root = a.context_dir.resolve(), a.project_root.resolve()
W, H = map(int, a.size.split("x"))
tag = a.size
SKIP_DIRS = {ctx.name, "output", "staging", "_stage_" + tag, "$RECYCLE.BIN", ".git"}
IMG_EXT = {".jpg", ".jpeg", ".png"}

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

# 1. docker pairs in the target size group
rows = []
for s in ["train", "val", "test"]:
    d = pd.read_csv(ctx / "splits" / f"{s}.csv"); d["split"] = s; rows.append(d)
df = pd.concat(rows, ignore_index=True)
df = df[[Image.open(ctx / p).size == (W, H) for p in df["image_path"]]].reset_index(drop=True)
print(f"{len(df)} docker pairs with image size {a.size}: " + ", ".join(f"{k} {v}" for k, v in df.split.value_counts().items()))

# 2. index originals by byte length, then confirm by md5
print("indexing project files (this can take a minute) ...")
by_len, json_idx = {}, {}
for dp, dn, fn in os.walk(root):
    dn[:] = [x for x in dn if x not in SKIP_DIRS]
    for f in fn:
        p = Path(dp) / f; ext = p.suffix.lower()
        if ext in IMG_EXT:
            by_len.setdefault(p.stat().st_size, []).append(p)
        elif ext == ".json":
            json_idx.setdefault(p.stem, []).append(p)
plan, problems = [], []
for r in df.itertuples():
    ip = ctx / r.image_path
    cands = by_len.get(ip.stat().st_size, [])
    h = md5(ip); orig = [c for c in cands if md5(c) == h]
    if not orig: problems.append((r.image_path, "original photo not found")); continue
    orig = orig[0]
    js = orig.with_suffix(".json")
    if not js.exists():
        found = json_idx.get(orig.stem, [])
        if len(found) == 1: js = found[0]
        else: problems.append((r.image_path, f"json not found/ambiguous for {orig.name} ({len(found)} candidates)")); continue
    plan.append((r, orig, js))
print(f"matched {len(plan)} of {len(df)} to original photo + json; problems: {len(problems)}")
for p in problems[:15]: print("  PROBLEM:", p)
stems = [o.stem for _, o, _ in plan]
dups = {s for s in stems if stems.count(s) > 1}
if dups: print("  WARNING: duplicate stems, these are skipped:", sorted(dups)[:10]); plan = [x for x in plan if x[1].stem not in dups]
if a.dry_run or not plan:
    print("dry run / nothing to do - stopping."); sys.exit(0)

# 3. staging + corrected json_to_mask.py
stage = root / ("_stage_" + tag); shutil.rmtree(stage, ignore_errors=True)
(stage / "in").mkdir(parents=True); (stage / "out").mkdir()
for r, orig, js in plan:
    shutil.copy2(orig, stage / "in" / orig.name); shutil.copy2(js, stage / "in" / js.name)
cmd = [sys.executable, str(a.json_to_mask), "--json_dir", str(stage / "in"),
       "--image_dir", str(stage / "in"), "--out_dir", str(stage / "out")]
print("running:", " ".join(cmd))
res = subprocess.run(cmd, capture_output=True, text=True)
print((res.stdout or "")[-800:]); print((res.stderr or "")[-800:])

# 4. swap masks in docker_context (with backup)
bak = ctx / f"masks_backup_{tag}"; bak.mkdir(exist_ok=True)
def overlay(ip, mp, label):
    im = np.array(Image.open(ip).convert("RGB")); m = np.array(Image.open(mp).convert("L")) > 0
    if m.shape == im.shape[:2]: im[m] = (0.45 * im[m] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
    t = Image.fromarray(im).resize((320, 240)); ImageDraw.Draw(t).text((4, 4), label, fill=(255, 255, 0)); return t
ok = bad = 0; tiles = []
for r, orig, js in plan:
    new = [q for q in [stage / "out" / (orig.stem + "_mask.png"), stage / "out" / (orig.stem + ".png")] if q.exists()]
    dst = ctx / r.mask_path
    if not new: bad += 1; print("  no mask produced for", orig.name); continue
    nm = np.array(Image.open(new[0]).convert("L"))
    if nm.shape != (H, W) or nm.max() == 0: bad += 1; print("  bad new mask (size/empty):", orig.name, nm.shape); continue
    if len(tiles) < 12:
        tiles += [overlay(ctx / r.image_path, dst, "OLD"), overlay(ctx / r.image_path, new[0], "NEW")]
    shutil.copy2(dst, bak / dst.name)
    Image.fromarray(((nm > 0) * 255).astype(np.uint8)).save(dst); ok += 1
print(f"\nreplaced {ok} masks, {bad} failed. Old masks saved in {bak}")
if tiles:
    sheet = Image.new("RGB", (640, 240 * (len(tiles) // 2)))
    for i, t in enumerate(tiles): sheet.paste(t, ((i % 2) * 320, (i // 2) * 240))
    sheet.save(ctx / f"fix_{tag}_check.png"); print("wrote", ctx / f"fix_{tag}_check.png", "(left OLD, right NEW)")
shutil.rmtree(stage, ignore_errors=True)
