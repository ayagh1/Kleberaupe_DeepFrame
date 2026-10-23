"""
benchmark_latency.py
--------------------
Measures the inference time per image (batch size 1) of the trained models on THIS machine.
It uses the same timing function as train.py (warm-up, then the mean of n runs).

Close other programs first, plug in the laptop and use the "best performance" power mode.
Run from the project folder (needs train.py next to it):

    docker compose run --rm -T -w /workspace kleberaupe-train \
        python benchmark_latency.py --runs_dir output_v2 --out_csv output_v2_eval/latency.csv

Add  --device cpu  to measure on the CPU as well (much slower).
"""
import argparse
import csv
import json
from pathlib import Path

import torch
from train import build_model, benchmark_inference

ap = argparse.ArgumentParser()
ap.add_argument("--runs_dir", required=True, type=Path)
ap.add_argument("--out_csv", required=True, type=Path)
ap.add_argument("--img_size", type=int, default=512)
ap.add_argument("--n_runs", type=int, default=200)
ap.add_argument("--repeats", type=int, default=3, help="repeat the measurement, report each")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

device = torch.device(a.device)
name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
print("device:", device, "-", name)

rows = []
for run in sorted(p for p in a.runs_dir.iterdir() if p.is_dir() and (p / "benchmark_summary.json").exists()):
    s = json.load(open(run / "benchmark_summary.json"))
    model, kind = build_model(s["model"], s["encoder"] if s["model"] != "segformer" else "resnet34")
    model.to(device).eval()  # weights do not change the speed, so best_model.pt is not needed
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    times = [benchmark_inference(model, kind, a.img_size, device, n_runs=a.n_runs) for _ in range(a.repeats)]
    best, mean = min(times), sum(times) / len(times)
    print(f"{run.name:30s} params={n_params:5.2f}M  latency ms: " + "  ".join(f"{t:.2f}" for t in times) +
          f"   mean={mean:.2f}")
    rows.append([run.name, s["model"], s["encoder"], round(n_params, 2), round(mean, 2), round(best, 2),
                 name, a.img_size, a.n_runs, a.repeats, s.get("inference_latency_ms_per_image")])
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

a.out_csv.parent.mkdir(parents=True, exist_ok=True)
with open(a.out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "model", "encoder", "params_M", "latency_ms_mean", "latency_ms_best",
                "device", "img_size", "n_runs", "repeats", "latency_ms_on_training_server"])
    w.writerows(rows)
print("wrote", a.out_csv)
