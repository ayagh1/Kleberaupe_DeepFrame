"""
inventory_project.py -- step 1 of the clean rebuild. Changes NOTHING in the scanned folder; only reads and reports.

Scans a folder (--root) and writes, to --out (default <root>/inventory/):
  images.csv    every image file: path, top folder, size WxH, ext, md5, is_mask_like, has_json (same stem)
  jsons.csv     every JSON: path, top folder, n_triples, max col0/col1/col2, matching image size,
                convention guess (does [row,x0,x1] fit the image? does [x,y0,y1]?)
  summary.txt   counts per folder/size, JSON convention per folder/size, duplicate photos across folders

Run from the project folder (C:\\Hiwi\\Kleberaupe_DeepFrame):
    python inventory_project.py
Takes a few minutes (hashes all images). Excludes docker_context, output, staging, _stage_*.
"""
import argparse, hashlib, json, os
from pathlib import Path
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path("."))
ap.add_argument("--out", type=Path, default=None, help="where to write the inventory (default: <root>/inventory)")
a = ap.parse_args()
root = a.root.resolve(); out = (a.out or root / "inventory").resolve(); out.mkdir(parents=True, exist_ok=True)
SKIP = {"docker_context", "output", "staging", "inventory", ".git", "__pycache__", "$RECYCLE.BIN"}
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

def triples(o):
    """all [a,b,c] integer triples under any 'Data' key (inside 'Segmentation' if present)"""
    if isinstance(o, dict):
        if "Data" in o and isinstance(o["Data"], list):
            for t in o["Data"]:
                if isinstance(t, (list, tuple)) and len(t) == 3: yield t
        for k, v in o.items():
            if k != "Data": yield from triples(v)
    elif isinstance(o, list):
        for v in o: yield from triples(v)

imgs, jss = [], []
stem_img = {}
for dp, dn, fn in os.walk(root):
    dn[:] = [d for d in dn if d not in SKIP and not d.startswith("_stage_")]
    rel = Path(dp).relative_to(root); top = rel.parts[0] if rel.parts else "."
    for f in fn:
        p = Path(dp) / f; ext = p.suffix.lower()
        if ext in IMG:
            try: w, h = Image.open(p).size
            except Exception: w = h = -1
            mask_like = "mask" in f.lower() or any("mask" in x.lower() for x in rel.parts)
            imgs.append(dict(path=str(p.relative_to(root)), top=top, w=w, h=h, size=f"{w}x{h}", ext=ext,
                             md5=md5(p), mask_like=mask_like, stem=p.stem, dir=str(rel)))
            if not mask_like: stem_img.setdefault((str(rel), p.stem), []).append((w, h))
        elif ext == ".json":
            jss.append(dict(path=str(p.relative_to(root)), top=top, stem=p.stem, dir=str(rel)))
    if len(imgs) % 5000 < 50 and imgs: print(f"  {len(imgs)} images ...", flush=True)

# JSON analysis
rows = []
for j in jss:
    r = dict(j); r.update(n_triples=0, max0=-1, max1=-1, max2=-1, img_size="", fits_row_x="", fits_x_row="", convention="no_image", error="")
    try:
        raw = (root / j["path"]).read_bytes()
        try: d = json.loads(raw.decode("utf-8-sig"))
        except UnicodeDecodeError: d = json.loads(raw.decode("latin-1"))
        t = list(triples(d.get("Segmentation", d) if isinstance(d, dict) else d))
        r["n_triples"] = len(t)
        if t:
            r["max0"] = max(int(x[0]) for x in t); r["max1"] = max(int(x[1]) for x in t); r["max2"] = max(int(x[2]) for x in t)
        sz = stem_img.get((j["dir"], j["stem"]))
        if sz and t:
            w, h = sz[0]; r["img_size"] = f"{w}x{h}"
            m12 = max(r["max1"], r["max2"])
            rx = r["max0"] < h and m12 < w         # [row, x0, x1]
            xr = r["max0"] < w and m12 < h         # [x, y0, y1]
            r["fits_row_x"], r["fits_x_row"] = rx, xr
            r["convention"] = "row_x(ok)" if rx and not xr else ("x_row(!)" if xr and not rx else ("both_fit(ambiguous)" if rx and xr else "neither_fits(!)"))
        elif not t: r["convention"] = "no_triples"
    except Exception as e:
        r["error"] = str(e)[:80]; r["convention"] = "unreadable"
    rows.append(r)

di = pd.DataFrame(imgs); dj = pd.DataFrame(rows)
jkeys = set(zip(dj["dir"], dj["stem"])) if len(dj) else set()
di["has_json"] = [(d, s) in jkeys for d, s in zip(di["dir"], di["stem"])]
di.drop(columns=["stem"]).to_csv(out / "images.csv", index=False); dj.to_csv(out / "jsons.csv", index=False)

L = []
def say(x=""): print(x); L.append(str(x))
ph = di[~di.mask_like]; mk = di[di.mask_like]
say(f"PHOTO-like files: {len(ph)}   MASK-like files: {len(mk)}   JSON files: {len(dj)}")
say("\n== photos by top folder / size / ext (with json next to it) ==")
say(ph.groupby(["top", "size", "ext"]).agg(n=("path", "count"), with_json=("has_json", "sum")).to_string())
say("\n== mask-like files by top folder / size ==")
say(mk.groupby(["top", "size"]).size().to_string() if len(mk) else "none")
if len(dj):
    say("\n== JSON coordinate convention vs matching photo size ==")
    say(dj.groupby(["top", "img_size", "convention"]).size().to_string())
    say("(row_x(ok) = [row,x0,x1] fits the photo; x_row(!) = only [x,y0,y1] fits -> JSON uses the OTHER convention)")
dup = ph[ph.duplicated("md5", keep=False)]
say(f"\n== exact duplicate photos (same content) ==\n{dup.md5.nunique()} contents appear more than once, {len(dup)} files in total")
if len(dup):
    say(dup.groupby("md5")["top"].agg(lambda s: " | ".join(sorted(set(s)))).value_counts().head(10).to_string())
say(f"\nwrote {out}\\images.csv, jsons.csv, summary.txt")
(out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
