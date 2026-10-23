# Kleberaupe_DeepFrame

Deep-learning segmentation of glue beads (German: *Kleberaupe*) in camera images of metal parts.
The project covers the whole pipeline: building a reliable dataset, training and comparing four
segmentation architectures, a statistically sound evaluation, inference speed measurements and a
reproducible Docker setup.

Developed by Aya Gherri during a HiWi position at IRAS, Hochschule Karlsruhe (HKA), 2026.

![status](https://img.shields.io/badge/PyTorch-2.6-red) ![docker](https://img.shields.io/badge/Docker-ready-blue)

## Task

Find the glue bead in an image: a binary mask, where every pixel is either bead or background.
The target is an industrial inspection setting, so both accuracy and speed matter.

## What was done

1. **Dataset engineering.** About 5,100 real photos (three image sizes) with JSON annotations, and 10,000
   rendered synthetic images. The data was rebuilt from the original files into a clean, traceable dataset
   (14,494 image-mask pairs, group-aware train/val/test split, manifest, automated verification).
2. **Model benchmark.** DeepLabV3+ (ResNet34 and MobileNetV2), U-Net (ResNet34) and SegFormer-B0,
   nine configurations in total, trained in Docker on an IRAS GPU server.
3. **Evaluation.** IoU on real photos per image size, group-bootstrap confidence intervals and paired
   comparisons, analysis of the worst cases.
4. **Speed.** Inference time per image for each architecture on a laptop GPU.
5. **Reproducibility.** One Docker image, one script for all runs, a check script for the dataset.

## Engineering challenges and solutions

| Challenge | Solution |
|---|---|
| Mixed sources: real photos and synthetic images, with mislabelled entries in the file lists | Every entry is checked by file type and origin. The dataset is rebuilt from the original files, not patched |
| Masks made from JSON run-length annotations; one image size had x and y swapped | All real masks were regenerated and compared pixel by pixel with fresh masks from the JSON files |
| Identical and near-identical photos in different files (same shot saved under several names, consecutive frames) leaked between train and test and made the scores too good | Exact duplicates found by md5, near-duplicates by thumbnail distance. Photos form groups and a whole group goes into one split. Train photos very close to a validation or test photo were deleted (607) |
| Far more synthetic than real images, while only real photos matter | Weighted sampling (`--real_boost`) balances real and synthetic images per epoch. A real-only run is the reference |
| A blended test score is dominated by easy synthetic images | The main metric is the IoU on real test photos only, split by image size |
| Small differences between models, correlated photos | Bootstrap over groups of similar photos (not single images) and paired differences between runs |
| Trust in the data after a rebuild | Independent check script (`tools/verify_final.py`) with nine checks, run also inside Docker |

## Results (clean dataset, real test photos)

| Model | Parameters | IoU real photos | Time per image (RTX 4060 laptop) |
|---|---|---|---|
| DeepLabV3+ ResNet34, 100 epochs | 22.4 M | 0.891 | 7.7 ms |
| DeepLabV3+ ResNet34, 20 epochs | 22.4 M | 0.882 | 7.7 ms |
| DeepLabV3+ MobileNetV2, 20 epochs | 4.4 M | 0.880 | 4.8 ms |
| U-Net ResNet34, 20 epochs | 24.4 M | 0.887 | 9.0 ms |
| SegFormer-B0, 20 epochs | 3.7 M | 0.878 | 6.4 ms |

- All nine configurations lie within 0.012 IoU, and most differences are within the confidence intervals.
- The small MobileNetV2 model has five times fewer parameters than ResNet34 at similar accuracy and is the fastest.
- Images of 1280x1024 pixels score higher (about 0.93) than 664x504 (about 0.87).
- About 10% of the real photos cause one third of the total error: thin beads, reflections, dark parts and labels
  that cover only part of a bead.

Full tables, intervals and discussion: `report/Kleberaupe_Report_Oct2026.pdf`. Result tables: `results/`.

## Repository layout

```
Dockerfile, docker-compose.yml, requirements-docker.txt   environment (PyTorch 2.6.0, CUDA 12.4)
train.py, dataset.py                                       training and data loading
run_all_v2.sh                                              trains all nine configurations
evaluate_by_size.py, evaluate_extra.py, benchmark_latency.py   evaluation and speed (need train.py)
analysis/    confidence intervals, worst cases, overlay sheets, result collection
tools/       dataset building and checks (make_clean_dataset.py, verify_final.py, ...)
dataset_manifest/   MANIFEST.csv, split files and the audit report of the clean dataset
results/     result tables (CSV) and logs of the nine runs (no model files)
report/      final report (LaTeX and PDF)
docs/        DATASET.md (how the dataset was built), HANDOVER.md (where everything is)
```

## Data (not in Git)

The images and model files are too large for Git (about 3.4 GB for the dataset). Their location is in
`docs/HANDOVER.md`. Unzip the data package and put its content in a folder `docker_context` in the repository folder:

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

# 4. IoU per image size for every run in output_v2/
docker compose run --rm -T -w /workspace/docker_context kleberaupe-train \
    python ../evaluate_by_size.py --runs_dir ../output_v2 --test_csv splits/test.csv --out_dir ../output_v2_eval

# 5. confidence intervals and worst photos
docker compose run --rm -T kleberaupe-train python analysis/analyze_ci.py \
    --per_image output_v2_eval/per_image_iou.csv --manifest dataset_manifest/MANIFEST.csv --out_dir output_v2_eval
docker compose run --rm -T kleberaupe-train python analysis/worst_cases.py \
    --per_image output_v2_eval/per_image_iou.csv --ctx docker_context --out_dir output_v2_eval

# 6. speed on this machine (plug in the laptop, close other programs)
docker compose run --rm -T -w /workspace kleberaupe-train python benchmark_latency.py \
    --runs_dir output_v2 --out_csv output_v2_eval/latency.csv
```

`train.py` writes `best_model.pt`, `epoch_log.csv` and `benchmark_summary.json` into the output folder.
The `test_iou` in `benchmark_summary.json` is a blended number (real and synthetic together). Use
`evaluate_by_size.py` for the IoU on real photos.

## Known limits and next steps

- One training run per configuration. Several seeds are needed to confirm differences of about 0.005.
- The 608x440 test set has only 14 images.
- Some labels cover only part of a visible bead. Completing them is the most promising way to raise the score.
- Speed is measured for the network only (512x512, batch size 1, full precision). Deployment needs a measurement on
  the target hardware including image loading, and an export (for example ONNX).

## License

No license has been chosen yet.
