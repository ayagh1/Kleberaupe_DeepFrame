"""
worst_cases.py
--------------
Shows the real TEST images that all models get wrong (lowest mean IoU over the runs),
with the ground-truth mask outline in red. If the red outline is NOT on the glue,
the label is wrong. If it is on the glue and the image is dark/blurry/odd, it is a hard image.

Runs on Windows, no GPU/Docker needed (numpy, pandas, Pillow):
    python worst_cases.py --per_image output_v2_eval\\per_image_iou.csv --ctx clean_dataset
Writes worst_cases_1.png (worst 24), worst_cases_2.png (next 24) into --out_dir.
"""
import argparse, os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--per_image", required=True)
ap.add_argument("--ctx", default="clean_dataset")
ap.add_argument("--out_dir", default="output_v2_eval")
ap.add_argument("--n", type=int, default=24)
a = ap.parse_args()

df = pd.read_csv(a.per_image)
runs = [c for c in df.columns if c not in ("image_path", "source", "size")]
df = df[df.source == "real"].copy()
df["mean_iou"] = df[runs].mean(axis=1)
df = df.sort_values("mean_iou").reset_index(drop=True)

# find mask path for each image from the test split CSV
t = pd.read_csv(os.path.join(a.ctx, "splits", "test.csv"))
mask_of = dict(zip(t["image_path"], t["mask_path"]))

T, C = 340, 6
for page in range(2):
    part = df.iloc[page * a.n:(page + 1) * a.n]
    if part.empty:
        break
    R = (len(part) + C - 1) // C
    S = Image.new("RGB", (C * T, R * T))
    for i, r in enumerate(part.itertuples()):
        im = Image.open(os.path.join(a.ctx, r.image_path)).convert("RGB")
        m = np.array(Image.open(os.path.join(a.ctx, mask_of[r.image_path]))) > 0
        e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        # thicken outline a little for the small tile
        e = e | np.roll(e, 1, 0) | np.roll(e, 1, 1)
        ar = np.array(im); ar[e] = (255, 0, 0)
        tile = Image.fromarray(ar).resize((T, T))
        d = ImageDraw.Draw(tile)
        d.rectangle([0, 0, T, 28], fill=(0, 0, 0))
        d.text((4, 2), f"{os.path.basename(r.image_path)}  {r.size}", fill=(255, 255, 0))
        d.text((4, 14), f"mean IoU {r.mean_iou:.2f}", fill=(255, 255, 255))
        S.paste(tile, ((i % C) * T, (i // C) * T))
    out = os.path.join(a.out_dir, f"worst_cases_{page + 1}.png")
    try:
        S.save(out)
    except OSError:
        out = out.replace(".png", "_x.png"); S.save(out)
    print("wrote", out)
