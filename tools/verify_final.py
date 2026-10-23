"""Independent final check of the clean dataset folder (reads only what will be shipped).
Usage: python verify_final.py --ctx clean_dataset
"""
import argparse, csv, hashlib, os, random, sys
import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", default="clean_dataset")
ap.add_argument("--n_sheet", type=int, default=24)
a = ap.parse_args()
ctx = a.ctx
bad = []
def fail(m): bad.append(m); print("  FAIL:", m)
def ok(m): print("  ok  :", m)

def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        r = list(csv.DictReader(f))
    return r

def cols(rows):
    h = list(rows[0].keys())
    ic = next(c for c in h if "image" in c.lower() or "img" in c.lower())
    mc = next(c for c in h if "mask" in c.lower())
    return h, ic, mc

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

S = {}
for d in ("splits", "splits_realonly"):
    for s in ("train", "val", "test"):
        p = os.path.join(ctx, d, s + ".csv")
        if not os.path.exists(p): fail("missing " + p); continue
        S[(d, s)] = read_csv(p)
h, ic, mc = cols(S[("splits", "train")])
print("CSV header:", h, " image col:", ic, " mask col:", mc)
print("first row :", S[("splits", "train")][0])

print("\n[1] files and paths")
tot = 0
for k, rows in S.items():
    for r in rows:
        for c in (ic, mc):
            v = r[c]
            if "\\" in v or os.path.isabs(v): fail(f"{k} non-relative/backslash path {v}"); break
            if not os.path.exists(os.path.join(ctx, v)): fail(f"{k} missing file {v}"); break
        tot += 1
ok(f"{tot} rows checked") if not bad else None

print("\n[2] counts")
for k, rows in S.items(): print("  ", k, len(rows))

print("\n[3] image/mask size, mask values, non-empty (all rows of 'splits')")
mism = empty = nonbin = 0
sizes = {}
for s in ("train", "val", "test"):
    for r in S[("splits", s)]:
        im = Image.open(os.path.join(ctx, r[ic])); m = Image.open(os.path.join(ctx, r[mc]))
        if im.size != m.size: mism += 1
        arr = np.array(m)
        u = np.unique(arr)
        if len(u) > 2 or (len(u) and u.max() not in (1, 255)): nonbin += 1
        if arr.max() == 0: empty += 1
        sizes[(s, im.size)] = sizes.get((s, im.size), 0) + 1
(fail if mism or empty or nonbin else lambda m: ok("all masks fit their image, binary, non-empty"))(
    f"size mismatch {mism}, empty {empty}, non-binary {nonbin}") if (mism or empty or nonbin) else ok("all masks fit their image, binary, non-empty")
for k in sorted(sizes): print("  ", k, sizes[k])

print("\n[4] no identical photo across splits (md5 of image files)")
hs = {}
for s in ("train", "val", "test"):
    hs[s] = {md5(os.path.join(ctx, r[ic])) for r in S[("splits", s)]}
for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
    n = len(hs[x] & hs[y])
    (fail(f"{n} identical photos in {x} and {y}") if n else ok(f"{x}/{y}: 0 shared photos"))

print("\n[5] file names unique across splits")
names = [r[ic] for s in ("train", "val", "test") for r in S[("splits", s)]]
(ok("unique") if len(names) == len(set(names)) else fail("duplicate file names"))

print("\n[6] realonly is real only and a subset of splits")
for s in ("train", "val", "test"):
    full = {r[ic] for r in S[("splits", s)]}
    ro = S[("splits_realonly", s)]
    exts = {os.path.splitext(r[ic])[1].lower() for r in ro}
    notin = [r[ic] for r in ro if r[ic] not in full]
    print(f"   {s}: {len(ro)} rows, extensions {exts}, not in full split: {len(notin)}")
    if exts - {".jpg", ".jpeg"} or notin: fail(f"realonly {s} not clean")

print("\n[7] real = jpg, synthetic = png (split 'splits')")
from collections import Counter
for s in ("train", "val", "test"):
    c = Counter(os.path.splitext(r[ic])[1].lower() for r in S[("splits", s)])
    print("  ", s, dict(c))

print("\n[8] MANIFEST consistent with splits")
mp = os.path.join(ctx, "MANIFEST.csv")
if os.path.exists(mp):
    man = read_csv(mp)
    mi = {r["new_image"] for r in man}
    allimg = {os.path.basename(n) for n in names}
    print("   manifest rows", len(man), " splits rows", len(names))
    (ok("same set of images") if {os.path.basename(x) for x in mi} == allimg else fail("manifest and splits differ"))
else:
    fail("no MANIFEST.csv")

print("\n[9] visual sheet: random real TEST images with mask outline -> final_check_sheet.png")
rows = [r for r in S[("splits", "test")] if os.path.splitext(r[ic])[1].lower() in (".jpg", ".jpeg")]
random.seed(1); pick = random.sample(rows, min(a.n_sheet, len(rows)))
T = 256; cols_n = 6; rn = (len(pick) + cols_n - 1) // cols_n
sheet = Image.new("RGB", (cols_n * T, rn * T))
for i, r in enumerate(pick):
    im = Image.open(os.path.join(ctx, r[ic])).convert("RGB")
    m = np.array(Image.open(os.path.join(ctx, r[mc]))) > 0
    e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    arr = np.array(im); arr[e] = (255, 0, 0)
    t = Image.fromarray(arr).resize((T, T)); ImageDraw.Draw(t).text((3, 3), os.path.basename(r[ic])[:30], fill=(255, 255, 0))
    sheet.paste(t, ((i % cols_n) * T, (i // cols_n) * T))
try: sheet.save("final_check_sheet.png")
except OSError: sheet.save("final_check_sheet2.png")

print("\n==== RESULT:", "ALL OK" if not bad else f"{len(bad)} PROBLEMS")
sys.exit(1 if bad else 0)
