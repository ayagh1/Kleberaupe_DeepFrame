"""
prune_unreferenced.py -- after rebuilding clean_dataset over an older build:
  1. checks that EVERY file the CSVs reference exists (missing = problem)
  2. finds files in data/images that NO csv references (stale leftovers from the old build)
  3. with --delete, removes only those stale files. Without --delete it only reports.

    python prune_unreferenced.py                 # report
    python prune_unreferenced.py --delete        # remove the stale files
Only touches <clean_dir>/data/images. Never touches the CSVs or anything referenced by them.
"""
import argparse
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--clean_dir", type=Path, default=Path("clean_dataset"))
ap.add_argument("--delete", action="store_true")
a = ap.parse_args()
c = a.clean_dir
ref = set()
for d in ["splits", "splits_realonly"]:
    for s in ["train", "val", "test"]:
        df = pd.read_csv(c / d / f"{s}.csv")
        ref |= set(df.image_path) | set(df.mask_path)
missing = [p for p in ref if not (c / p).exists()]
files = {f"data/images/{p.name}" for p in (c / "data" / "images").iterdir() if p.is_file()}
stale = sorted(files - ref)
print(f"referenced by the CSVs: {len(ref)} files;  on disk: {len(files)};  MISSING: {len(missing)};  stale (unreferenced): {len(stale)}")
for m in missing[:10]: print("  MISSING:", m)
if missing: raise SystemExit("some referenced files are missing - do not use this folder")
if stale and a.delete:
    for p in stale: (c / p).unlink()
    print(f"deleted {len(stale)} stale files")
elif stale: print("run again with --delete to remove them")
