"""
split_dataset.py
-----------------
Builds train/val/test manifest CSVs from your images + masks, keeping the
real vs. synthetic ratio consistent across splits (stratified split) so
validation/test aren't accidentally skewed toward one source.

Assumes: for each image, its mask (produced by json_to_mask.py) is named
"<image_stem>_mask.png" and lives in --mask_dir.

Source detection: pass --real_dir and --synthetic_dir as two separate image
folders. If you keep everything in one folder, use --pattern to regex-match
"synthetic" filenames (anything not matching is treated as "real").

Usage (two folders):
    python split_dataset.py --real_dir ./images/real --synthetic_dir ./images/synthetic \
        --mask_dir ./masks --out_dir ./splits

Usage (multiple real sources + one synthetic source, e.g. DatasetK + DatasetMixed
as separate real datasets, each with their own mask folder from json_to_mask.py,
plus one synthetic source from seg_to_mask.py):
    python split_dataset.py \
        --real_dir "DatasetK" --real_mask_dir "DatasetK/masks" \
        --real_dir "DatasetMixed/mix for upload" --real_mask_dir "DatasetMixed/masks" \
        --synthetic_dir "Dataset/glue_bead_10000_coco_dist_zcam_664x504/images" \
        --synthetic_mask_dir "masks_synthetic" \
        --out_dir ./splits

Usage (one folder + filename pattern):
    python split_dataset.py --images_dir ./images --pattern "synthetic" \
        --mask_dir ./masks --out_dir ./splits
"""

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def collect_rows(image_dir: Path, mask_dir: Path, source: str, prefix: str = None) -> list[dict]:
    """prefix: if given, only files starting with this string are treated as
    training images. Needed for folders like the synthetic renderer's
    images/ dir, which mixes rgb_*.png (the actual photos), dis_*.png
    (depth maps) and seg_*.png (segmentation source, already consumed by
    seg_to_mask.py) together — only rgb_ should become a training input."""
    rows = []
    for img_path in sorted(image_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        if prefix and not img_path.name.startswith(prefix):
            continue
        mask_path = mask_dir / f"{img_path.stem}_mask.png"
        if not mask_path.exists():
            print(f"  [skip] no mask for {img_path.name}")
            continue
        rows.append({"image_path": str(img_path), "mask_path": str(mask_path), "source": source})
    return rows


def collect_rows_by_pattern(image_dir: Path, mask_dir: Path, pattern: str) -> list[dict]:
    rows = []
    regex = re.compile(pattern, re.IGNORECASE)
    for img_path in sorted(image_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        mask_path = mask_dir / f"{img_path.stem}_mask.png"
        if not mask_path.exists():
            print(f"  [skip] no mask for {img_path.name}")
            continue
        source = "synthetic" if regex.search(img_path.name) else "real"
        rows.append({"image_path": str(img_path), "mask_path": str(mask_path), "source": source})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mask_dir", type=Path, default=None,
                         help="Shared mask folder, used when a source doesn't have its "
                              "own --real_mask_dir/--synthetic_mask_dir given")
    parser.add_argument("--out_dir", required=True, type=Path)

    # Multiple real sources supported: repeat --real_dir (and matching --real_mask_dir,
    # in the same order) once per real dataset folder.
    parser.add_argument("--real_dir", action="append", default=[], type=Path)
    parser.add_argument("--real_mask_dir", action="append", default=[], type=Path)

    # Synthetic sources also support multiple, same pairing convention.
    parser.add_argument("--synthetic_dir", action="append", default=[], type=Path)
    parser.add_argument("--synthetic_mask_dir", action="append", default=[], type=Path)

    parser.add_argument("--images_dir", type=Path, default=None)
    parser.add_argument("--pattern", type=str, default="synthetic",
                         help="Regex matched against filename to tag as synthetic "
                              "(only used with --images_dir)")
    parser.add_argument("--synthetic_prefix", type=str, default="rgb_",
                         help="Only files starting with this prefix are treated as "
                              "training images when scanning --synthetic_dir folders "
                              "(handles folders that also contain dis_/seg_ files). "
                              "Pass '' to disable filtering.")
    parser.add_argument("--real_prefix", type=str, default="",
                         help="Same idea as --synthetic_prefix, but for --real_dir folders "
                              "(usually not needed — real folders are typically clean already)")
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    def resolve_mask_dirs(image_dirs: list, mask_dirs: list, source: str) -> list:
        """Pairs each image dir with its mask dir positionally; falls back to
        the shared --mask_dir if a specific one wasn't given for that source."""
        if mask_dirs and len(mask_dirs) != len(image_dirs):
            raise ValueError(
                f"Got {len(image_dirs)} --{'real' if source == 'real' else 'synthetic'}_dir "
                f"but {len(mask_dirs)} matching --{'real' if source == 'real' else 'synthetic'}_mask_dir "
                f"— pass one mask dir per image dir, in the same order.")
        if not mask_dirs:
            if args.mask_dir is None:
                raise ValueError(f"No mask dir given for {source} source(s) — pass "
                                  f"--{'real' if source == 'real' else 'synthetic'}_mask_dir "
                                  f"or a shared --mask_dir")
            mask_dirs = [args.mask_dir] * len(image_dirs)
        return mask_dirs

    rows: list[dict] = []
    if args.real_dir or args.synthetic_dir:
        real_masks = resolve_mask_dirs(args.real_dir, args.real_mask_dir, "real")
        for img_dir, mask_dir in zip(args.real_dir, real_masks):
            print(f"Scanning real source: {img_dir}")
            rows += collect_rows(img_dir, mask_dir, "real", prefix=args.real_prefix or None)

        synth_masks = resolve_mask_dirs(args.synthetic_dir, args.synthetic_mask_dir, "synthetic")
        for img_dir, mask_dir in zip(args.synthetic_dir, synth_masks):
            print(f"Scanning synthetic source: {img_dir}")
            rows += collect_rows(img_dir, mask_dir, "synthetic", prefix=args.synthetic_prefix or None)
    elif args.images_dir:
        if args.mask_dir is None:
            raise ValueError("--images_dir mode requires --mask_dir")
        rows += collect_rows_by_pattern(args.images_dir, args.mask_dir, args.pattern)
    else:
        raise ValueError("Provide --real_dir/--synthetic_dir (repeatable), or --images_dir + --pattern")

    df = pd.DataFrame(rows)
    if df.empty:
        print("No image/mask pairs found — check your paths.")
        return

    print(f"Collected {len(df)} image/mask pairs "
          f"({(df.source == 'real').sum()} real, {(df.source == 'synthetic').sum()} synthetic)")

    train_df, temp_df = train_test_split(
        df, test_size=args.val_frac + args.test_frac,
        stratify=df["source"], random_state=args.seed)
    rel_test = args.test_frac / (args.val_frac + args.test_frac)
    val_df, test_df = train_test_split(
        temp_df, test_size=rel_test,
        stratify=temp_df["source"], random_state=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.out_dir / "train.csv", index=False)
    val_df.to_csv(args.out_dir / "val.csv", index=False)
    test_df.to_csv(args.out_dir / "test.csv", index=False)

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = split_df["source"].value_counts().to_dict()
        print(f"{name}: {len(split_df)} images -> {counts}")


if __name__ == "__main__":
    main()
