"""
evaluate_by_size.py
-------------------
Evaluates every trained run in a folder on the TEST set and reports the IoU
separately for real and synthetic images and for each real image size.
(train.py only reports one blended test number, which is mostly synthetic.)

IoU is computed like in train.py: images/masks resized to --img_size, threshold 0.5,
IoU per image, then averaged.

Run it like the training, from inside the dataset folder (so the CSV paths work):
    docker compose run --rm -T -w /workspace/clean_dataset kleberaupe-train \
        python ../evaluate_by_size.py --runs_dir ../output_v2 \
        --test_csv splits/test.csv --out_dir ../output_v2_eval

Needs next to it: train.py and dataset.py (same folder as this file).
Outputs (in --out_dir):
    per_size_results.csv   long table: run, group, n, mean_iou, median_iou
    per_size_table.csv     one row per run, one column per group (mean IoU)
    per_image_iou.csv      IoU of every test image for every run (used by analyze_ci.py)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def iou_np(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """pred, target: bool arrays (B, H, W). Returns IoU per image (empty/empty = 1)."""
    inter = (pred & target).sum(axis=(1, 2)).astype(np.float64)
    union = (pred | target).sum(axis=(1, 2)).astype(np.float64)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def image_sizes(df, csv_path: Path):
    """Original image size 'WxH' of every row, found without decoding the image."""
    base = csv_path.resolve().parent
    out = []
    for p in df["image_path"]:
        for cand in (Path(p), base.parent / p, base / p):
            if cand.exists():
                with Image.open(cand) as im:
                    out.append(f"{im.size[0]}x{im.size[1]}")
                break
        else:
            raise FileNotFoundError(f"cannot find image {p}")
    return out


def group_stats(ious, sources, sizes):
    """Returns {group_name: (n, mean, median)}."""
    ious = np.asarray(ious, dtype=np.float64)
    sources = np.asarray(sources)
    sizes = np.asarray(sizes)
    groups = {"all": np.ones(len(ious), bool),
              "real": sources == "real",
              "synthetic": sources == "synthetic"}
    for s in sorted(set(sizes[sources == "real"])):
        groups[f"real_{s}"] = (sources == "real") & (sizes == s)
    out = {}
    for name, m in groups.items():
        if m.sum() == 0:
            continue
        v = ious[m]
        out[name] = (int(m.sum()), float(v.mean()), float(np.median(v)))
    return out


def main():
    import torch
    from torch.utils.data import DataLoader
    from dataset import GlueSegDataset
    from train import build_model, forward_logits

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", required=True, type=Path)
    ap.add_argument("--test_csv", required=True, type=str)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    ds = GlueSegDataset(a.test_csv, img_size=a.img_size, train=False)
    sources = list(ds.df["source"].values)
    sizes = image_sizes(ds.df, Path(a.test_csv))
    print(f"test set: {len(ds)} images")
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)

    runs = sorted(p for p in a.runs_dir.iterdir()
                  if p.is_dir() and (p / "best_model.pt").exists())
    if not runs:
        raise SystemExit(f"no run folders with best_model.pt in {a.runs_dir}")

    long_rows, table, all_groups, per_image = [], {}, [], {}
    for run in runs:
        summ = json.load(open(run / "benchmark_summary.json"))
        model, kind = build_model(summ["model"], summ.get("encoder", "resnet34")
                                  if summ["model"] != "segformer" else "resnet34")
        model.load_state_dict(torch.load(run / "best_model.pt", map_location=device,
                                         weights_only=True))
        model.to(device).eval()

        ious = []
        with torch.no_grad():
            for images, masks, _ in loader:
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = forward_logits(model, kind, images.to(device), a.img_size)
                pred = (torch.sigmoid(logits.float()) > 0.5).cpu().numpy()
                ious.extend(iou_np(pred, masks.numpy() > 0.5).tolist())
        assert len(ious) == len(sources), "row count mismatch"

        per_image[run.name] = ious
        stats = group_stats(ious, sources, sizes)
        for g, (n, mean, med) in stats.items():
            long_rows.append([run.name, g, n, round(mean, 4), round(med, 4)])
            if g not in all_groups:
                all_groups.append(g)
        table[run.name] = {g: round(v[1], 4) for g, v in stats.items()}
        print(f"{run.name:32s} " + "  ".join(f"{g}={v[1]:.4f}" for g, v in stats.items()))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(a.out_dir / "per_size_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "group", "n", "mean_iou", "median_iou"]); w.writerows(long_rows)
    with open(a.out_dir / "per_size_table.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run"] + all_groups)
        for r, d in table.items():
            w.writerow([r] + [d.get(g, "") for g in all_groups])
    with open(a.out_dir / "per_image_iou.csv", "w", newline="") as f:
        names = list(per_image)
        w = csv.writer(f); w.writerow(["image_path", "source", "size"] + names)
        for i, p in enumerate(ds.df["image_path"].values):
            w.writerow([p, sources[i], sizes[i]] + [round(per_image[n][i], 5) for n in names])
    print("\nwrote", a.out_dir / "per_size_results.csv", "and per_size_table.csv")


if __name__ == "__main__":
    main()
