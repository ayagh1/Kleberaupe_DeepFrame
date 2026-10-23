"""
json_to_mask.py
----------------
Converts custom "Kleberaupe" (glue bead) segmentation JSON annotations into
binary PNG masks suitable for training U-Net / DeepLabV3+ / SegFormer etc.

Expected JSON format (as seen in the dataset), a LIST of annotation objects:
[
  {
    "Comment": "",
    "ClassName": "Kleberaupe",
    "Tag": 0,
    "Left": 290, "Top": 149, "Right": 376, "Bottom": 358,
    "Segmentation": {
      "Type": "Mask",
      "Data": [
        [row, x_start, x_end],   # one triple per masked row
        ...
      ]
    }
  },
  ...  # possibly more objects/instances in the same image
]

Each [row, x_start, x_end] triple means: in row `row`, columns x_start..x_end
(inclusive) belong to the glue-bead mask. Multiple objects are OR-combined
since this is single-class (binary) segmentation.

NOTE (fixed 2026-09-27): earlier versions of this file assumed the triple was
[x, y_start, y_end] (column-fill). Inspection of real annotation data (e.g.
000001_00000007__IO.json, bounding box Left:290 Top:149 Right:376 Bottom:358)
showed the first value of each triple climbing 149, 150, 151, ... matching
`Top`, i.e. a row/y-coordinate, not `x`. The format is actually row-fill:
[row, x_start, x_end]. The old assumption produced transposed, wrongly
positioned masks. See build_mask() below for the corrected logic.

Usage:
    python json_to_mask.py --json_dir ./jsons --image_dir ./images --out_dir ./masks

Matching strategy: for each "<stem>.json" (or "*_IO.json") file, we look for
an image file with the same stem in --image_dir (.png/.jpg/.jpeg/.bmp/.tif),
open it to get (width, height), and rasterize the mask to that exact size.
If no matching image is found, pass --width/--height to use fixed dimensions
instead (mask size then won't be verified against a real image).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def load_json_any_encoding(path: Path):
    """Some annotation tools (common on Windows) save JSON in encodings other
    than plain UTF-8 (UTF-16 with/without BOM being the most common). Try a
    sequence of likely encodings and use the first one that both decodes
    cleanly AND parses as valid JSON (a wrong encoding can decode without
    raising, but produce garbage text that fails json.loads)."""
    raw = path.read_bytes()
    encodings_to_try = ["utf-8-sig", "utf-8", "utf-16", "utf-16-le", "utf-16-be",
                         "cp1252", "latin-1"]

    last_error = None
    for enc in encodings_to_try:
        try:
            text = raw.decode(enc)
            return json.loads(text)
        except (UnicodeDecodeError, UnicodeError, json.JSONDecodeError) as e:
            last_error = e
            continue

    raise ValueError(f"Could not decode {path} with any of {encodings_to_try}: {last_error}")


def find_matching_image(json_path: Path, image_dir: Path) -> Path | None:
    """Find an image file whose stem matches the json file's stem.
    Handles suffixes like '..._IO.json' -> strips known suffix patterns."""
    candidates = [json_path.stem]
    # common pattern seen in the dataset: "000001_00000007_IO"
    stripped = re.sub(r"(_IO)$", "", json_path.stem)
    if stripped != json_path.stem:
        candidates.append(stripped)

    for stem in candidates:
        for ext in IMAGE_EXTS:
            candidate = image_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def build_mask(annotations: list, width: int, height: int) -> np.ndarray:
    """Rasterize all annotation objects (OR-combined) into a single binary mask.

    Each Segmentation.Data triple is [row, x_start, x_end]: in row `row`,
    columns x_start..x_end (inclusive) are set. (Fixed 2026-09-27 — see
    module docstring for the proof this is row-fill, not column-fill.)
    """
    mask = np.zeros((height, width), dtype=np.uint8)

    for ann in annotations:
        seg = ann.get("Segmentation", {})
        if seg.get("Type") != "Mask":
            continue
        for triple in seg.get("Data", []):
            if len(triple) != 3:
                continue
            row, x_start, x_end = triple
            if not (0 <= row < height):
                continue
            x0 = max(0, min(x_start, x_end))
            x1 = min(width - 1, max(x_start, x_end))
            mask[row, x0 : x1 + 1] = 255

    return mask


def process_folder(json_dir: Path, image_dir: Path, out_dir: Path,
                    fixed_width: int | None, fixed_height: int | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_files = sorted(json_dir.glob("*.json"))

    if not json_files:
        print(f"No .json files found in {json_dir}")
        return

    n_ok, n_skipped, n_failed = 0, 0, 0
    failed_files = []
    for jf in json_files:
        try:
            annotations = load_json_any_encoding(jf)
        except Exception as e:
            print(f"  [FAILED] {jf.name}: could not parse JSON ({e})")
            n_failed += 1
            failed_files.append(jf.name)
            continue

        if isinstance(annotations, dict):
            annotations = [annotations]

        img_path = find_matching_image(jf, image_dir)
        if img_path is not None:
            with Image.open(img_path) as im:
                width, height = im.size
        elif fixed_width and fixed_height:
            width, height = fixed_width, fixed_height
        else:
            print(f"  [skip] {jf.name}: no matching image found and no "
                  f"--width/--height given")
            n_skipped += 1
            continue

        mask = build_mask(annotations, width, height)
        out_path = out_dir / f"{jf.stem}_mask.png"
        Image.fromarray(mask, mode="L").save(out_path)
        n_ok += 1

    print(f"Done. {n_ok} masks written to {out_dir}, {n_skipped} skipped (no image match), "
          f"{n_failed} failed (could not parse JSON).")
    if failed_files:
        print("Files that failed to parse (check these manually — likely corrupted "
              "or saved in an unusual encoding):")
        for name in failed_files:
            print(f"  - {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json_dir", required=True, type=Path,
                         help="Directory containing the annotation .json files")
    parser.add_argument("--image_dir", required=True, type=Path,
                         help="Directory containing the corresponding images")
    parser.add_argument("--out_dir", required=True, type=Path,
                         help="Directory to write binary PNG masks to")
    parser.add_argument("--width", type=int, default=None,
                         help="Fallback mask width if no matching image is found")
    parser.add_argument("--height", type=int, default=None,
                         help="Fallback mask height if no matching image is found")
    args = parser.parse_args()

    process_folder(args.json_dir, args.image_dir, args.out_dir,
                    args.width, args.height)


if __name__ == "__main__":
    main()