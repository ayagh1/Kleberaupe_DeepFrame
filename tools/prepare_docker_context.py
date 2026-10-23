r"""
prepare_docker_context.py
--------------------------
Packages ONLY the image/mask files actually referenced in your train/val/test
split CSVs into a clean folder structure suitable for a Docker build context.

Why this exists: your working folder (Kleberaupe_DeepFrame) also contains the
original zip archives, unused dis_/seg_ synthetic frames, and CSVs with
Windows-style absolute paths (C:\...) that won't resolve inside a Linux
container. This script copies just what's needed and rewrites the CSVs to
use simple relative Linux-style paths that work identically on your machine
and inside the container.

Usage:
    python prepare_docker_context.py \
        --train_csv splits/train.csv --val_csv splits/val.csv --test_csv splits/test.csv \
        --out_dir ./docker_context

Output structure:
    docker_context/
        data/images/train_000001.jpg, train_000001_mask.png, ...
        splits/train.csv, val.csv, test.csv   (paths rewritten to "data/images/...")

Files are renamed with a split-prefixed running index (train_000001, val_000001, ...)
to avoid filename collisions between your different source datasets (DatasetK,
DatasetMixed, and the synthetic set all have their own naming conventions that
could otherwise clash).
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd


def package_split(df: pd.DataFrame, split_name: str, out_data_dir: Path) -> pd.DataFrame:
    new_rows = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        img_src = Path(row.image_path)
        mask_src = Path(row.mask_path)

        new_stem = f"{split_name}_{i:06d}"
        img_dst = out_data_dir / f"{new_stem}{img_src.suffix.lower()}"
        mask_dst = out_data_dir / f"{new_stem}_mask.png"

        shutil.copy2(img_src, img_dst)
        shutil.copy2(mask_src, mask_dst)

        new_rows.append({
            "image_path": f"data/images/{img_dst.name}",
            "mask_path": f"data/images/{mask_dst.name}",
            "source": row.source,
        })

    return pd.DataFrame(new_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train_csv", required=True, type=str)
    parser.add_argument("--val_csv", required=True, type=str)
    parser.add_argument("--test_csv", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=Path)
    args = parser.parse_args()

    data_dir = args.out_dir / "data" / "images"
    splits_dir = args.out_dir / "splits"
    data_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    total_size = 0
    for split_name, csv_path in [("train", args.train_csv), ("val", args.val_csv), ("test", args.test_csv)]:
        df = pd.read_csv(csv_path)
        print(f"Packaging {split_name}: {len(df)} pairs...")
        new_df = package_split(df, split_name, data_dir)
        new_df.to_csv(splits_dir / f"{split_name}.csv", index=False)
        print(f"  -> wrote {splits_dir / f'{split_name}.csv'}")

    total_size = sum(f.stat().st_size for f in data_dir.iterdir()) / (1024 ** 3)
    print(f"\nDone. Total data size: {total_size:.2f} GB in {args.out_dir}")
    print("This is your Docker build context data — the Dockerfile will COPY "
          "this whole folder into the image.")


if __name__ == "__main__":
    main()
