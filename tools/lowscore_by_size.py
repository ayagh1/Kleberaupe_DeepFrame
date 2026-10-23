"""
lowscore_by_size.py -- do the badly aligned masks concentrate in one image-size group (e.g. 608x440)?
Reads docker_context/diagnose/pairing_report.csv (from check_pairing.py) and the image headers.
    python lowscore_by_size.py [--thr 2.0]
Prints a table size x source: how many pairs, how many below the threshold, and the share.
Writes docker_context/diagnose/lowscore_by_size.csv (the low-score rows with their size).
"""
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--context_dir", type=Path, default=Path("docker_context"))
ap.add_argument("--thr", type=float, default=2.0)
a = ap.parse_args()
d = pd.read_csv(a.context_dir / "diagnose" / "pairing_report.csv")
d["size"] = [ "x".join(map(str, Image.open(a.context_dir / p).size)) for p in d.image_path]
d["ext"] = d.image_path.str.lower().str.extract(r"(\.[a-z]+)$")[0]
d["src"] = d.source.where(d.source == "real", "synthetic")
d["low"] = d.edge_score < a.thr
t = d.groupby(["src", "size", "ext"]).agg(pairs=("low", "size"), low=("low", "sum"))
t["share_%"] = (100 * t.low / t.pairs).round(1)
print(f"pairs with edge score < {a.thr}:\n"); print(t.to_string())
d[d.low].sort_values("edge_score").to_csv(a.context_dir / "diagnose" / "lowscore_by_size.csv", index=False)
