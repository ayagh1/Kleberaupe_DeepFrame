# Kleberaupe_DeepFrame

Segmentation of the glue bead (Kleberaupe) in camera images of metal parts.
Models: DeepLabV3+ (ResNet34, MobileNetV2), U-Net (ResNet34), SegFormer-B0.
Author: Aya Gherri (HiWi at IRAS, HKA). Supervisors: Philipp Augenstein, Till Weber.

> The dataset in this repository's data package was rebuilt in October 2026 after four data problems
> were found (wrong tags, swapped masks, a wrong real-only list, photos in train and test).
> Results from before that date are not valid and are not part of this repository.

## Results (clean dataset, real test photos)

| Run | Params | IoU real photos | Latency RTX 4060 laptop |
|---|---|---|---|
| DeepLabV3+ ResNet34, 100 epochs | 22.4 M | 0.891 | 7.7 ms |
| DeepLabV3+ ResNet34, 20 epochs (boost 2.0) | 22.4 M | 0.882 | 7.7 ms |
| DeepLabV3+ MobileNetV2, 20 epochs | 4.4 M | 0.880 | 4.8 ms |
| U-Net ResNet34, 20 epochs | 24.4 M | 0.887 | 9.0 ms |
| SegFormer-B0, 20 epochs | 3.7 M | 0.878 | 6.4 ms |

All nine runs are within 0.012 of each other, and most differences are not clear (95% intervals overlap).
Real photos score lower than synthetic ones (about 0.88 against 0.98). 1280x1024 photos score higher
(about 0.93) than 664x504 photos (about 0.87). Full tables, intervals and discussion: `report/Kleberaupe_Report_Oct2026.pdf`
and the CSV files in `results/`.

## Folder layout

```
Dockerfile, docker-compose.yml, requirements-docker.txt   environment (PyTorch 2.6.0, CUDA 12.4)
train.py, dataset.py                                       training and data loading
run_all_v2.sh                                              trains all nine configurations
evaluate_by_size.py, evaluate_extra.py, benchmark_latency.py   evaluation and speed (need train.py)
analysis/    analyze_ci.py (confidence intervals), worst_cases.py, size_sheets.py, collect_results.py
tools/       dataset building and checks (make_clean_dataset.py, verify_final.py, ...)
dataset_manifest/   MANIFEST.csv, split CSV files and the audit report of the clean dataset
results/     result tables (CSV) and the logs of the nine runs (no model files)
report/      final report (LaTeX and PDF)
docs/        DATASET.md (how the dataset was built), HANDOVER.md (where everything is)
```

## Data (not in Git)

The images and the model files are too large for Git (about 3.4 GB for the dataset).
Location of the data package (`handoff_v2.zip`) and of the model files: see `docs/HANDOVER.md`.

Unzip `handoff_v2.zip` and put its content in a folder named `docker_context` in the repository folder (the handoff folder may be called `handoff_v2` or `clean_dataset`, rename it):

```
docker_context/
    data/images/            image and mask files
    splits/                 train.csv, val.csv, test.csv
    splits_realonly/        train.csv, val.csv, test.csv
```

The CSV files have the columns `image_path, mask_path, source` (`real` or `synthetic`).

## Quick start (Docker, NVIDIA GPU)

```bash
docker compose build

# 1. check the dataset (ends with "RESULT: ALL OK")
docker compose run --rm -T kleberaupe-train python tools/verify_final.py --ctx docker_context

# 2. train one configuration (example: DeepLabV3+ ResNet34, 20 epochs)
docker compose run --rm -T -w /workspace/docker_context kleberaupe-train \
    python ../train.py --train_csv splits/train.csv --val_csv splits/val.csv --test_csv splits/test.csv \
    --model deeplabv3plus --encoder resnet34 --epochs 20 --real_boost 2.0 --img_size 512 --batch_size 8 \
    --output_dir ../output_v2/my_run

# 3. train all nine configurations (results in output_v2/)
nohup bash run_all_v2.sh > run_all_v2.log 2>&1 &

# 4. IoU per image size for every run in output_v2/ (writes output_v2_eval/)
docker compose run --rm -T -w /workspace/docker_context kleberaupe-train \
    python ../evaluate_by_size.py --runs_dir ../output_v2 --test_csv splits/test.csv --out_dir ../output_v2_eval

# 5. confidence intervals and the worst photos
docker compose run --rm -T kleberaupe-train python analysis/analyze_ci.py \
    --per_image output_v2_eval/per_image_iou.csv --manifest dataset_manifest/MANIFEST.csv --out_dir output_v2_eval
docker compose run --rm -T kleberaupe-train python analysis/worst_cases.py \
    --per_image output_v2_eval/per_image_iou.csv --ctx docker_context --out_dir output_v2_eval

# 6. speed on this machine (close other programs, laptop plugged in)
docker compose run --rm -T -w /workspace kleberaupe-train python benchmark_latency.py \
    --runs_dir output_v2 --out_csv output_v2_eval/latency.csv
```

`train.py` writes `best_model.pt`, `epoch_log.csv` and `benchmark_summary.json` into the output folder.
Note: the `test_iou` in `benchmark_summary.json` is a blended number (real and synthetic images together).
Use `evaluate_by_size.py` for the IoU on real photos.

## How the dataset was built

See `docs/DATASET.md`. In short: wrong images removed, all real masks made again from the original JSON files and
compared with them, identical and near-identical photos grouped and split by group, real train photos that look
like a validation or test photo deleted (607 photos). The tools are in `tools/`, and the check is `tools/verify_final.py`.

## Known limits

- One training run per configuration (no seeds), so differences of about 0.005 are not reliable.
- The 608x440 test set has only 14 images.
- Photos from the same recording that are similar but not close (RMS above 6) can still be in train and test.
- Some labels cover only a part of a visible bead, which limits the IoU on those photos.
- Speed values are for the network only (512x512, batch size 1, full precision), without image loading.

## License

No license has been chosen yet (to be agreed with IRAS).
