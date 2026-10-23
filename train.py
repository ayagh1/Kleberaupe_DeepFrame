"""
train.py
--------
Trains a binary glue-bead segmentation model and logs exactly the numbers
needed for the CNN-vs-transformer benchmark: wall-clock time per epoch,
validation mIoU per epoch, final test mIoU, and single-image inference
latency.

Supported --model values:
    unet          -> segmentation_models_pytorch U-Net
    deeplabv3plus -> segmentation_models_pytorch DeepLabV3+
    segformer     -> HuggingFace SegFormer (nvidia/segformer-b0, pretrained)

For unet/deeplabv3plus, --encoder selects the backbone (default resnet34).
Use a lighter one (e.g. --encoder resnet18 or --encoder mobilenet_v2) to
compare accuracy/speed tradeoffs against the resnet34 baseline.

Usage:
    python train.py --train_csv splits/train.csv --val_csv splits/val.csv \
        --test_csv splits/test.csv --model deeplabv3plus --encoder resnet34 \
        --epochs 20 --batch_size 8 --img_size 512 --output_dir runs/deeplabv3plus_resnet34

    python train.py --train_csv splits/train.csv --val_csv splits/val.csv \
        --test_csv splits/test.csv --model deeplabv3plus --encoder mobilenet_v2 \
        --epochs 20 --batch_size 8 --img_size 512 --output_dir runs/deeplabv3plus_mobilenet

    python train.py --train_csv splits/train.csv --val_csv splits/val.csv \
        --test_csv splits/test.csv --model segformer --epochs 20 \
        --batch_size 8 --img_size 512 --output_dir runs/segformer

Outputs (in --output_dir):
    best_model.pt       - checkpoint with highest val mIoU
    epoch_log.csv        - per-epoch time + loss + mIoU (the benchmark data)
    benchmark_summary.json - final test mIoU, params, inference latency
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import GlueSegDataset


# --------------------------------------------------------------------------
# Model builders
# --------------------------------------------------------------------------

def build_model(name: str, encoder_name: str = "resnet34"):
    if name in ("unet", "deeplabv3plus"):
        import segmentation_models_pytorch as smp
        cls = smp.Unet if name == "unet" else smp.DeepLabV3Plus
        model = cls(encoder_name=encoder_name, encoder_weights="imagenet",
                    in_channels=3, classes=1)
        return model, "cnn"

    if name == "segformer":
        from transformers import SegformerForSemanticSegmentation
        model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b0-finetuned-ade-512-512",
            num_labels=1, ignore_mismatched_sizes=True)
        return model, "segformer"

    raise ValueError(f"Unknown model: {name}")


def forward_logits(model, kind: str, images: torch.Tensor, out_size: int) -> torch.Tensor:
    """Returns per-pixel logits of shape (B, out_size, out_size)."""
    if kind == "cnn":
        logits = model(images)  # (B, 1, H, W)
        return logits.squeeze(1)

    # segformer: outputs are downsampled, need to upsample back to mask size
    outputs = model(pixel_values=images)
    logits = outputs.logits  # (B, 1, h, w) at reduced resolution
    logits = F.interpolate(logits, size=(out_size, out_size),
                            mode="bilinear", align_corners=False)
    return logits.squeeze(1)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def iou_score(pred_logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    intersection = (pred * target).sum(dim=(1, 2))
    union = ((pred + target) > 0).float().sum(dim=(1, 2))
    iou = torch.where(union > 0, intersection / union, torch.ones_like(union))
    return iou.mean().item()


# --------------------------------------------------------------------------
# Train / eval loops
# --------------------------------------------------------------------------

def run_epoch(model, kind, loader, device, img_size, optimizer=None, scaler=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()

    total_loss, total_iou, n_batches = 0.0, 0.0, 0
    criterion = nn.BCEWithLogitsLoss()
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for images, masks, _sources in loader:
            images, masks = images.to(device), masks.to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = forward_logits(model, kind, images, img_size)
                loss = criterion(logits, masks)

            if train_mode:
                optimizer.zero_grad()
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item()
            total_iou += iou_score(logits.detach().float(), masks)
            n_batches += 1

    return total_loss / max(n_batches, 1), total_iou / max(n_batches, 1)


def benchmark_inference(model, kind, img_size, device, n_runs: int = 50) -> float:
    """Returns average single-image inference latency in milliseconds."""
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    with torch.no_grad():
        for _ in range(5):  # warm-up
            forward_logits(model, kind, dummy, img_size)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(n_runs):
            forward_logits(model, kind, dummy, img_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    return (elapsed / n_runs) * 1000.0


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train_csv", required=True, type=str)
    parser.add_argument("--val_csv", required=True, type=str)
    parser.add_argument("--test_csv", required=True, type=str)
    parser.add_argument("--model", required=True, choices=["unet", "deeplabv3plus", "segformer"])
    parser.add_argument("--encoder", type=str, default="resnet34",
                         help="Backbone for unet/deeplabv3plus (ignored for segformer). "
                              "Common options: resnet34 (default), resnet18 (faster/lighter), "
                              "mobilenet_v2 (fastest/lightest), efficientnet-b0.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_schedule", type=str, default="none", choices=["none", "cosine"],
                         help="'cosine' decays LR smoothly to ~0 over the full run -- "
                              "recommended for long training runs (40+ epochs) where a "
                              "fixed LR tends to plateau.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--real_boost", type=float, default=1.0,
                         help="Controls how much real images are oversampled per epoch "
                              "relative to synthetic ones. 1.0 (default) = real and "
                              "synthetic each contribute equally per epoch regardless of "
                              "their actual counts (auto-balanced). Values > 1.0 favor "
                              "real images further beyond parity, e.g. 2.0 makes a real "
                              "image roughly twice as likely to be sampled as a synthetic "
                              "one after balancing. 0.0 disables weighting entirely (natural, "
                              "unweighted sampling by raw frequency, the original behavior).")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = GlueSegDataset(args.train_csv, img_size=args.img_size, train=True)
    val_ds = GlueSegDataset(args.val_csv, img_size=args.img_size, train=False)
    test_ds = GlueSegDataset(args.test_csv, img_size=args.img_size, train=False)

    if args.real_boost > 0:
        # Inverse-frequency weighting so real and synthetic each contribute
        # equally per epoch by default (real_boost=1.0), regardless of how
        # unbalanced the raw counts are. real_boost > 1.0 pushes further
        # toward real images beyond that parity point.
        sources = train_ds.df["source"].values
        counts = {s: (sources == s).sum() for s in set(sources)}
        sample_weights = [
            (1.0 / counts[s]) * (args.real_boost if s == "real" else 1.0)
            for s in sources
        ]
        n_real, n_synth = counts.get("real", 0), counts.get("synthetic", 0)
        print(f"Weighted sampling ON (real_boost={args.real_boost}): "
              f"{n_real} real / {n_synth} synthetic images in training set, "
              f"resampled to balance per epoch.")
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                   num_workers=args.num_workers, pin_memory=True,
                                   drop_last=True)
    else:
        print("Weighted sampling OFF (--real_boost 0): natural frequency sampling.")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                   num_workers=args.num_workers, pin_memory=True,
                                   drop_last=True)  # avoids a leftover batch of size 1,
                                                     # which breaks BatchNorm during training

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    model, kind = build_model(args.model, args.encoder)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} ({kind}) — {n_params / 1e6:.1f}M parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    scheduler = None
    if args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        print(f"LR schedule: cosine annealing from {args.lr} down to ~0 over {args.epochs} epochs")
    else:
        print(f"LR schedule: none (fixed at {args.lr})")

    log_path = args.output_dir / "epoch_log.csv"
    best_val_iou = -1.0
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_iou", "lr", "epoch_time_sec"])

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_loss, _ = run_epoch(model, kind, train_loader, device, args.img_size, optimizer, scaler)
            val_loss, val_iou = run_epoch(model, kind, val_loader, device, args.img_size, optimizer=None)
            epoch_time = time.perf_counter() - t0
            current_lr = optimizer.param_groups[0]["lr"]

            if scheduler is not None:
                scheduler.step()

            writer.writerow([epoch, train_loss, val_loss, val_iou, current_lr, epoch_time])
            f.flush()
            print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_iou={val_iou:.4f} lr={current_lr:.2e} time={epoch_time:.1f}s")

            if val_iou > best_val_iou:
                best_val_iou = val_iou
                torch.save(model.state_dict(), args.output_dir / "best_model.pt")

    # Final test evaluation with best checkpoint
    model.load_state_dict(torch.load(args.output_dir / "best_model.pt", weights_only=True))
    test_loss, test_iou = run_epoch(model, kind, test_loader, device, args.img_size, optimizer=None)
    latency_ms = benchmark_inference(model, kind, args.img_size, device)

    summary = {
        "model": args.model,
        "encoder": args.encoder if args.model != "segformer" else "n/a",
        "real_boost": args.real_boost,
        "params_millions": round(n_params / 1e6, 2),
        "best_val_iou": round(best_val_iou, 4),
        "test_iou": round(test_iou, 4),
        "inference_latency_ms_per_image": round(latency_ms, 2),
        "device": str(device),
        "img_size": args.img_size,
    }
    with open(args.output_dir / "benchmark_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Benchmark Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()