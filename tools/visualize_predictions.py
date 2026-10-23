"""
visualize_predictions.py
--------------------------
Generates side-by-side comparison images (original | ground truth overlay |
prediction overlay) for the best and worst-performing test images. Numbers
alone don't show HOW a model fails -- this does.

Usage:
    python visualize_predictions.py \
        --checkpoint output/deeplabv3plus_boosted2x/best_model.pt \
        --model deeplabv3plus --encoder resnet34 --threshold 0.4 \
        --test_csv splits/test.csv --img_size 512 \
        --output_dir output/deeplabv3plus_boosted2x/error_analysis \
        --n_worst 10 --n_best 5

Outputs (in --output_dir):
    worst_001_iou0.XX.png, worst_002_..., ...   - lowest-IoU test images
    best_001_iou0.XX.png, ...                   - highest-IoU test images
    Each image is a 3-panel: original photo | ground truth mask (green) |
    predicted mask (red), with the sample's IoU and source (real/synthetic)
    in the filename and a text label on the image itself.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import GlueSegDataset, IMAGENET_MEAN, IMAGENET_STD
from train import build_model, forward_logits
from evaluate_extra import per_sample_iou


def unnormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """Reverses the ImageNet normalization dataset.py applies, returning a
    standard uint8 RGB image for visualization."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = img_tensor * std + mean
    img = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    return img


def make_panel(image_rgb: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray,
                iou: float, source: str) -> np.ndarray:
    h, w = gt_mask.shape
    gt_overlay = image_rgb.copy()
    gt_overlay[gt_mask > 0] = (0.5 * gt_overlay[gt_mask > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)

    pred_overlay = image_rgb.copy()
    pred_overlay[pred_mask > 0] = (0.5 * pred_overlay[pred_mask > 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)

    panel = np.concatenate([image_rgb, gt_overlay, pred_overlay], axis=1)
    panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    label = f"IoU={iou:.3f}  source={source}  |  original / ground truth (green) / prediction (red)"
    cv2.putText(panel, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return panel


@torch.no_grad()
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
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n_worst", type=int, default=10)
    parser.add_argument("--n_best", type=int, default=5)
    parser.add_argument("--source", type=str, default="all", choices=["all", "real", "synthetic"],
                         help="Restrict ranking to one source before picking best/worst. "
                              "Without this, 'best' is dominated by synthetic images since "
                              "they score much higher on average -- use --source real to see "
                              "the best real-image predictions specifically.")
    parser.add_argument("--output_dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, kind = build_model(args.model, args.encoder)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    test_ds = GlueSegDataset(args.test_csv, img_size=args.img_size, train=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)

    print("Running inference and scoring every test image...")
    records = []  # (iou, image_tensor, gt_mask, pred_mask, source)
    for images, masks, sources in test_loader:
        images_dev = images.to(device)
        logits = forward_logits(model, kind, images_dev, args.img_size)
        probs = torch.sigmoid(logits).cpu()

        for i in range(probs.shape[0]):
            iou = per_sample_iou(probs[i], masks[i], args.threshold)
            pred_mask = (probs[i] > args.threshold).float().numpy()
            records.append((iou, images[i], masks[i].numpy(), pred_mask, sources[i]))

    if args.source != "all":
        before = len(records)
        records = [r for r in records if r[4] == args.source]
        print(f"Filtered to source='{args.source}': {len(records)}/{before} images")

    records.sort(key=lambda r: r[0])  # ascending: worst first

    def save_group(group, prefix):
        for rank, (iou, img_t, gt_mask, pred_mask, source) in enumerate(group, start=1):
            image_rgb = unnormalize(img_t)
            panel = make_panel(image_rgb, gt_mask, pred_mask, iou, source)
            fname = f"{prefix}_{rank:03d}_iou{iou:.2f}_{source}.png"
            cv2.imwrite(str(args.output_dir / fname), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    print(f"Saving {args.n_worst} worst and {args.n_best} best cases to {args.output_dir}")
    save_group(records[:args.n_worst], "worst")
    save_group(records[-args.n_best:][::-1], "best")

    print("Done.")


if __name__ == "__main__":
    main()
