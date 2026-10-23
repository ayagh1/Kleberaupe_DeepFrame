"""
check_mask_flip.py
--------------------
Tests whether the mask is affected by a coordinate-flip bug (a common cause
of "right shape, wrong position" symptoms -- e.g. an annotation tool storing
y=0 at the bottom while image arrays assume y=0 at the top).

Generates FOUR versions of the mask overlay on the same original photo:
    1. normal        (as currently generated)
    2. vertical flip   (y' = height - 1 - y)
    3. horizontal flip (x' = width - 1 - x)
    4. both flipped    (180 degree rotation)

Look at all four and see which one (if any) actually lands on the real
glue bead. If #1 (normal) is correct, there's no bug. If #2, #3, or #4
lines up instead, that tells us exactly which coordinate transform is
wrong and needs fixing in json_to_mask.py.

Usage:
    python check_mask_flip.py --image DatasetK/000001_00000007__IO.jpg \
        --json DatasetK/000001_00000007__IO.json --output flip_check.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_json_any_encoding(path: Path):
    raw = path.read_bytes()
    for enc in ["utf-8-sig", "utf-8", "utf-16", "utf-16-le", "utf-16-be", "cp1252", "latin-1"]:
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, UnicodeError, json.JSONDecodeError):
            continue
    raise ValueError(f"Could not decode {path}")


def build_mask_from_json(json_path: Path, width: int, height: int) -> np.ndarray:
    annotations = load_json_any_encoding(json_path)
    if isinstance(annotations, dict):
        annotations = [annotations]

    mask = np.zeros((height, width), dtype=np.uint8)
    for ann in annotations:
        seg = ann.get("Segmentation", {})
        if seg.get("Type") != "Mask":
            continue
        for triple in seg.get("Data", []):
            if len(triple) != 3:
                continue
            x, y_start, y_end = triple
            if not (0 <= x < width):
                continue
            y0 = max(0, min(y_start, y_end))
            y1 = min(height - 1, max(y_start, y_end))
            mask[y0:y1 + 1, x] = 255
    return mask


def overlay(image_arr: np.ndarray, mask: np.ndarray, label: str) -> np.ndarray:
    out = image_arr.copy()
    m = mask > 127
    out[m] = (0.5 * out[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    out = np.array(Image.fromarray(out))
    from PIL import ImageDraw, Image as PILImage
    pil = PILImage.fromarray(out)
    draw = ImageDraw.Draw(pil)
    draw.rectangle([0, 0, pil.width, 22], fill=(255, 255, 255))
    draw.text((5, 4), label, fill=(0, 0, 0))
    return np.array(pil)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    width, height = image.size
    image_arr = np.array(image)
    print(f"Image resolution: {width}x{height}")

    mask_normal = build_mask_from_json(args.json, width, height)

    # Full set of 8 axis-aligned transforms (the dihedral group), covering every
    # simple flip/rotation/coordinate-swap that could explain "right shape, wrong
    # orientation" -- not just the 4 flips tested before. Note: 90-degree rotations
    # change a WxH mask into HxW, so those panels get resized back to WxH just for
    # side-by-side display (this resize is only for visualization, not a claim
    # about which one is correct -- correctness is judged by looking, not by size).
    transforms = {
        "1: normal": mask_normal,
        "2: vertical flip": mask_normal[::-1, :],
        "3: horizontal flip": mask_normal[:, ::-1],
        "4: 180 rotate": mask_normal[::-1, ::-1],
        "5: transpose (swap x/y)": mask_normal.T,
        "6: rotate 90 CW": np.rot90(mask_normal, k=-1),
        "7: rotate 90 CCW": np.rot90(mask_normal, k=1),
        "8: anti-transpose": mask_normal.T[::-1, ::-1],
    }

    panels = []
    for label, m in transforms.items():
        if m.shape != (height, width):
            m = np.array(Image.fromarray(m).resize((width, height), Image.NEAREST))
        panels.append(overlay(image_arr, m, label))

    rows = [np.concatenate(panels[i:i+2], axis=1) for i in range(0, 8, 2)]
    grid = np.concatenate(rows, axis=0)

    Image.fromarray(grid).save(args.output)
    print(f"Saved 8-panel comparison to {args.output}")
    print("\nLook at all eight. Whichever one actually lands on the real glue "
          "bead (matching both position AND shape/orientation) tells us the "
          "correct transform. If panel 1 (normal) is right, there's no bug.")


if __name__ == "__main__":
    main()