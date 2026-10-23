"""
evaluate_extra.py
------------------
Two evaluations on an already-trained checkpoint, both answering questions
a single test_iou number can't:

1. PER-SOURCE BREAKDOWN: is accuracy actually similar on real vs. synthetic
   test images, or is the blended test_iou hiding a real domain gap?

2. THRESHOLD TUNING: we've been converting the model's probability output
   to a binary mask using a fixed 0.5 cutoff. This sweeps thresholds on the
   validation set to find the one that actually maximizes IoU, then reports
   test accuracy (overall and per-source) at both 0.5 and the tuned value.

Usage:
    python evaluate_extra.py \
        --checkpoint runs/deeplabv3plus/best_model.pt \
        --model deeplabv3plus --encoder resnet34 \
        --val_csv splits/val.csv --test_csv splits/test.csv \
        --img_size 512 --output_dir runs/deeplabv3plus

Outputs (in --output_dir):
    threshold_sweep.csv     - IoU at each tested threshold (on validation set)
    extra_eval_summary.json - per-source IoU at threshold=0.5 and at the tuned
                               threshold, plus the tuned threshold value itself
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import GlueSegDataset
from train import build_model, forward_logits


@torch.no_grad()
def collect_predictions(model, kind, loader, device, img_size):
    """Runs the model once over a loader and returns per-sample probability
    maps, ground-truth masks, and source labels -- all kept on CPU so we can
    cheaply re-threshold them many times without re-running the model."""
    model.eval()
    all_probs, all_masks, all_sources = [], [], []

    for images, masks, sources in loader:
        images = images.to(device)
        logits = forward_logits(model, kind, images, img_size)
        probs = torch.sigmoid(logits).cpu()

        for i in range(probs.shape[0]):
            all_probs.append(probs[i])
            all_masks.append(masks[i])
            all_sources.append(sources[i])

    return all_probs, all_masks, all_sources


def per_sample_iou(prob: torch.Tensor, mask: torch.Tensor, threshold: float) -> float:
    pred = (prob > threshold).float()
    intersection = (pred * mask).sum().item()
    union = ((pred + mask) > 0).float().sum().item()
    return intersection / union if union > 0 else 1.0


def mean_iou(probs, masks, threshold: float) -> float:
    ious = [per_sample_iou(p, m, threshold) for p, m in zip(probs, masks)]
    return sum(ious) / len(ious) if ious else 0.0


def mean_iou_by_source(probs, masks, sources, threshold: float) -> dict:
    by_source = {}
    for p, m, s in zip(probs, masks, sources):
        by_source.setdefault(s, []).append(per_sample_iou(p, m, threshold))
    return {s: sum(v) / len(v) for s, v in by_source.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=["unet", "deeplabv3plus", "segformer"])
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--val_csv", required=True, type=str)
    parser.add_argument("--test_csv", required=True, type=str)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, kind = build_model(args.model, args.encoder)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.to(device)

    val_ds = GlueSegDataset(args.val_csv, img_size=args.img_size, train=False)
    test_ds = GlueSegDataset(args.test_csv, img_size=args.img_size, train=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)

    print("Running inference on validation set (for threshold tuning)...")
    val_probs, val_masks, _ = collect_predictions(model, kind, val_loader, device, args.img_size)

    print("Running inference on test set (for source breakdown)...")
    test_probs, test_masks, test_sources = collect_predictions(
        model, kind, test_loader, device, args.img_size)

    # --- Threshold sweep on validation set ---
    thresholds = [round(t, 2) for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
    sweep_results = {t: mean_iou(val_probs, val_masks, t) for t in thresholds}
    best_threshold = max(sweep_results, key=sweep_results.get)

    print("\nThreshold sweep (validation set):")
    with open(args.output_dir / "threshold_sweep.csv", "w") as f:
        f.write("threshold,val_iou\n")
        for t in thresholds:
            marker = "  <- best" if t == best_threshold else ""
            print(f"  {t}: {sweep_results[t]:.4f}{marker}")
            f.write(f"{t},{sweep_results[t]:.4f}\n")

    # --- Per-source breakdown, at both 0.5 and the tuned threshold ---
    default_by_source = mean_iou_by_source(test_probs, test_masks, test_sources, 0.5)
    tuned_by_source = mean_iou_by_source(test_probs, test_masks, test_sources, best_threshold)
    default_overall = mean_iou(test_probs, test_masks, 0.5)
    tuned_overall = mean_iou(test_probs, test_masks, best_threshold)

    summary = {
        "best_threshold": best_threshold,
        "threshold_0.5": {"overall_test_iou": round(default_overall, 4),
                           "by_source": {k: round(v, 4) for k, v in default_by_source.items()}},
        f"threshold_{best_threshold}": {"overall_test_iou": round(tuned_overall, 4),
                                         "by_source": {k: round(v, 4) for k, v in tuned_by_source.items()}},
    }

    with open(args.output_dir / "extra_eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Extra Evaluation Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
