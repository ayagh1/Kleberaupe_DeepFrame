"""
seg_to_mask.py
---------------
Converts the synthetic dataset's ready-made color-coded segmentation images
(seg_*.png, from the Omniverse/Replicator-style renderer) into binary glue
masks, matching the naming convention expected by split_dataset.py /
train.py: "<rgb_image_stem>_mask.png".

No JSON parsing needed for this dataset -- the seg_*.png images already
paint each category in a flat color (per result.json's "categories" field):
    glue bead ("capsule"): RGB (255, 255, 255)
    nozzle:                RGB (46, 220, 66)
    background:            RGB (0, 0, 0)

This script isolates the glue-bead color into a binary mask. Change
--glue_color if your categories.json ever assigns a different color.

Usage:
    python seg_to_mask.py \
        --seg_dir "Dataset/glue_bead_10000_coco_dist_zcam_664x504/images" \
        --out_dir ./masks_synthetic \
        --glue_color 255 255 255

Matches files by replacing the "seg_" prefix with "rgb_" to name the output
mask after its corresponding RGB image (so it plugs directly into
split_dataset.py alongside the rgb_*.png files as --images_dir).
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def seg_to_binary_mask(seg_path: Path, glue_color: tuple, tolerance: int = 0) -> np.ndarray:
    img = np.array(Image.open(seg_path).convert("RGB"))
    target = np.array(glue_color)
    if tolerance == 0:
        match = np.all(img == target, axis=-1)
    else:
        diff = np.abs(img.astype(int) - target.astype(int))
        match = np.all(diff <= tolerance, axis=-1)
    return (match.astype(np.uint8)) * 255


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seg_dir", required=True, type=Path,
                         help="Folder containing seg_*.png files")
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--glue_color", nargs=3, type=int, default=[255, 255, 255],
                         metavar=("R", "G", "B"))
    parser.add_argument("--tolerance", type=int, default=0,
                         help="Per-channel tolerance for color matching (0 = exact match)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seg_files = sorted(args.seg_dir.glob("seg_*.png"))

    if not seg_files:
        print(f"No seg_*.png files found in {args.seg_dir}")
        return

    n_ok = 0
    for seg_path in seg_files:
        rgb_stem = "rgb_" + seg_path.stem[len("seg_"):]
        mask = seg_to_binary_mask(seg_path, tuple(args.glue_color), args.tolerance)
        out_path = args.out_dir / f"{rgb_stem}_mask.png"
        Image.fromarray(mask, mode="L").save(out_path)
        n_ok += 1

    print(f"Done. {n_ok} masks written to {args.out_dir}")


if __name__ == "__main__":
    main()
