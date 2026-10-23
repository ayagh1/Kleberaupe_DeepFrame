"""
analyze_ci.py
-------------
Confidence intervals for the per-size results, and paired comparisons between runs.
Reads output_v2_eval/per_image_iou.csv (written by evaluate_by_size.py).

Photos from the same recording are similar, so the bootstrap resamples whole GROUPS
(the 'group' column of MANIFEST.csv) and not single images. This keeps the intervals honest.

Run on the PC (no GPU, no Docker needed; needs numpy and pandas):
    python analyze_ci.py --per_image output_v2_eval\\per_image_iou.csv ^
        --manifest clean_dataset\\MANIFEST.csv --out_dir output_v2_eval

Outputs: ci_per_run.csv, ci_pairs.csv (and prints both).
"""
import argparse
import os
import numpy as np
import pandas as pd

PAIRS = [  # (run A, run B): question
    ("deeplabv3plus_100ep", "deeplabv3plus_40ep"),       # 100 vs 40 epochs
    ("deeplabv3plus_40ep", "deeplabv3plus_boosted2x"),   # 40 vs 20 epochs
    ("deeplabv3plus_realonly", "deeplabv3plus_40ep"),    # real only vs real+synthetic (same epochs)
    ("deeplabv3plus_boosted3x", "deeplabv3plus_boosted2x"),
    ("deeplabv3plus_boosted", "deeplabv3plus_boosted2x"),
    ("deeplabv3plus_mobilenet", "deeplabv3plus_boosted2x"),
    ("segformer_full", "deeplabv3plus_boosted2x"),
    ("unet_boosted2x", "deeplabv3plus_boosted2x"),
]


def cluster_boot(vals, groups, n_boot, rng):
    """vals: (N, R) IoU matrix; groups: (N,) labels. Returns (point (R,), boot (B, R)) of the mean,
    resampling whole groups."""
    codes, uniq = pd.factorize(groups)
    G = len(uniq)
    S = np.zeros((G, vals.shape[1])); C = np.zeros(G)
    np.add.at(S, codes, vals); np.add.at(C, codes, 1.0)
    point = S.sum(0) / C.sum()
    idx = rng.integers(0, G, size=(n_boot, G))
    boot = S[idx].sum(1) / C[idx].sum(1)[:, None]
    return point, boot, G


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per_image", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    df = pd.read_csv(a.per_image)
    man = pd.read_csv(a.manifest)
    man["key"] = man["new_image"].map(lambda p: os.path.basename(str(p)))
    gmap = dict(zip(man["key"], man["group"]))
    df["key"] = df["image_path"].map(lambda p: os.path.basename(str(p)))
    df["group"] = df["key"].map(gmap)
    miss = df["group"].isna().sum()
    if miss:
        print(f"WARNING: {miss} test images not found in MANIFEST; each counted as its own group")
        df.loc[df["group"].isna(), "group"] = ["solo_" + k for k in df.loc[df["group"].isna(), "key"]]
    runs = [c for c in df.columns if c not in ("image_path", "source", "size", "key", "group")]

    subsets = {"real": df["source"] == "real"}
    for s in sorted(df.loc[df["source"] == "real", "size"].unique()):
        subsets[f"real_{s}"] = (df["source"] == "real") & (df["size"] == s)

    rows, prow = [], []
    for name, m in subsets.items():
        sub = df[m]
        if len(sub) == 0:
            continue
        vals = sub[runs].to_numpy(float)
        point, boot, G = cluster_boot(vals, sub["group"].to_numpy(), a.n_boot, rng)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, r in enumerate(runs):
            rows.append([r, name, len(sub), G, round(point[j], 4), round(lo[j], 4), round(hi[j], 4)])
        ri = {r: j for j, r in enumerate(runs)}
        for A, B in PAIRS:
            if A in ri and B in ri:
                d = vals[:, ri[A]] - vals[:, ri[B]]
                dv = np.stack([d, np.zeros_like(d)], axis=1)
                dp, db, _ = cluster_boot(dv, sub["group"].to_numpy(), a.n_boot, rng)
                dlo, dhi = np.percentile(db[:, 0], [2.5, 97.5])
                prow.append([A, B, name, round(dp[0], 4), round(dlo, 4), round(dhi, 4),
                             "yes" if (dlo > 0 or dhi < 0) else "no"])
    ci = pd.DataFrame(rows, columns=["run", "group", "n_images", "n_groups", "mean_iou", "ci_low", "ci_high"])
    pr = pd.DataFrame(prow, columns=["run_A", "run_B", "group", "A_minus_B", "ci_low", "ci_high", "clear_difference"])
    os.makedirs(a.out_dir, exist_ok=True)
    ci.to_csv(os.path.join(a.out_dir, "ci_per_run.csv"), index=False)
    pr.to_csv(os.path.join(a.out_dir, "ci_pairs.csv"), index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print("\n=== IoU with 95% interval (group bootstrap) ===")
    print(ci[ci.group == "real"].sort_values("mean_iou", ascending=False).to_string(index=False))
    print("\n=== Paired differences A - B, real photos ===")
    print(pr[pr.group == "real"].to_string(index=False))
    print("\n(all groups are in the CSV files)")


if __name__ == "__main__":
    main()
