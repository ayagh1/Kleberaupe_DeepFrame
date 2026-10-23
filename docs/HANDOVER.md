# Handover

Fill in the locations before the last working day.

| What | Where |
|---|---|
| Dataset package (`handoff_v2.zip`, 3.4 GB) | TODO: path or link |
| Model files of the nine runs (`output_v2/*/best_model.pt`, 639 MB) | TODO: path or link |
| Evaluation results (`output_v2_eval/`) | TODO (the small tables are also in `results/`) |
| Raw data (original photos and JSON files) | TODO |
| Final report | `report/Kleberaupe_Report_Oct2026.pdf` |

Best models: `deeplabv3plus_100ep` (highest IoU on real photos, 0.891) and `deeplabv3plus_mobilenet`
(0.880, but 4.4 M parameters and the fastest, 4.8 ms on the laptop GPU).

## How to continue

1. Put the data into `docker_context/` (see `README.md`) and run `tools/verify_final.py`.
2. For several seeds, add a `--seed` option to `train.py` (it does not exist yet) and repeat the best configurations.
3. Check the labels of the worst photos (`analysis/worst_cases.py`) and complete incomplete labels. Then train again.
4. For the industry partner: measure the speed on their hardware, including image loading and post-processing,
   and export the chosen model (for example to ONNX).

## Open points

- Server GPU used for the training runs: TODO (ask Philipp).
- License: not chosen.
