"""
post_process.py
-----------------
Applies morphological cleanup (opening + closing) and small-blob removal to
a trained model's raw predictions, and measures whether it actually helps
IoU -- rather than assuming cleaner-looking masks are better-scoring masks.

Usage:
    python post_process.py \
        --checkpoint output/deeplabv3plus_boosted2x/best_model.pt \
        --model deeplabv3plus --encoder resnet34 --threshold 0.4 \
        --test_csv splits/test.csv --img_size 512 \
        --output_dir output/deeplabv3plus_boosted2x

Outputs (in --output_dir):
    post_process_summary.json - IoU before/after, overall and by source
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import GlueSegDataset
from train import build_model
from evaluate_extra import collect_predictions, per_sample_iou


def clean_mask(binary_mask: np.ndarray, kernel_size: int, min_area: int) -> np.ndarray:
    """Morphological opening (removes small speckle noise), then closing
    (fills small holes inside the glue region), then drops any remaining
    connected component smaller than min_area pixels (leftover specks)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cleaned = np.zeros_like(closed)
    for label_id in range(1, n_labels):  # skip label 0 (background)
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label_id] = 1
    return cleaned


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=["unet", "deeplabv3plus", "segformer"])
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--test_csv", required=True, type=str)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5,
                         help="Probability cutoff for binarizing predictions before cleanup")
    parser.add_argument("--kernel_size", type=int, default=5,
                         help="Morphological structuring element size (pixels)")
    parser.add_argument("--min_area", type=int, default=50,
                         help="Connected components smaller than this (pixels) are dropped")
    parser.add_argument("--output_dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, kind = build_model(args.model, args.encoder)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.to(device)

    test_ds = GlueSegDataset(args.test_csv, img_size=args.img_size, train=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)

    print("Running inference on test set...")
    probs, masks, sources = collect_predictions(model, kind, test_loader, device, args.img_size)

    before_ious, after_ious = [], []
    by_source_before, by_source_after = {}, {}

    print(f"Applying post-processing (kernel={args.kernel_size}, min_area={args.min_area})...")
    for prob, mask, source in zip(probs, masks, sources):
        raw_binary = (prob > args.threshold).float().numpy().astype(np.uint8)
        cleaned = clean_mask(raw_binary, args.kernel_size, args.min_area)
        cleaned_t = torch.from_numpy(cleaned).float()

        iou_before = per_sample_iou(prob, mask, args.threshold)  # raw, un-cleaned
        # for "after", compare the cleaned binary mask directly (threshold irrelevant now)
        intersection = (cleaned_t * mask).sum().item()
        union = ((cleaned_t + mask) > 0).float().sum().item()
        iou_after = intersection / union if union > 0 else 1.0

        before_ious.append(iou_before)
        after_ious.append(iou_after)
        by_source_before.setdefault(source, []).append(iou_before)
        by_source_after.setdefault(source, []).append(iou_after)

    summary = {
        "threshold": args.threshold,
        "kernel_size": args.kernel_size,
        "min_area": args.min_area,
        "overall_iou_before": round(sum(before_ious) / len(before_ious), 4),
        "overall_iou_after": round(sum(after_ious) / len(after_ious), 4),
        "by_source_before": {s: round(sum(v) / len(v), 4) for s, v in by_source_before.items()},
        "by_source_after": {s: round(sum(v) / len(v), 4) for s, v in by_source_after.items()},
    }

    with open(args.output_dir / "post_process_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Post-Processing Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
