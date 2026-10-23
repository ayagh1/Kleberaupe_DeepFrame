# The clean dataset (v2, October 2026)

## Problems that were found and fixed

| Problem | Fix |
|---|---|
| 25 images tagged "real" were synthetic .png files with masks that do not fit | Every "real" row that is not a .jpg was removed |
| `realonly` was not real only | Real-only lists are built from the clean splits (every file is a .jpg) |
| 608x440 masks had x and y swapped | All masks were made again from the original JSON files with the fixed `json_to_mask.py` |
| Same photo in train and test (8.1% of val, 7.2% of test were identical to train photos) | Identical and near-identical photos form groups, and a group stays in one split. Real train photos within RMS 6 of a val/test photo were deleted (607 of 3568) |

## Steps of `tools/make_clean_dataset.py`

1. Read the old split files. Drop mis-tagged real images (25). 5126 real images at the start, 5101 kept.
2. Find identical photos (md5; 850 pairs). Compare real photos as 32x32 grey thumbnails: RMS 2 or less means the same shot.
3. Make groups (the 5101 real photos form 3936 groups). Split by group into train, validation and test.
   The split keeps the real/synthetic proportions.
4. Delete real train photos within RMS 6 of a real val/test photo.
5. Audit: no identical photo in two splits, no group in two splits, real files are .jpg, every mask has the size of its image
   and is not empty. Write the images with new names (`train_000000.png`), the split files, `MANIFEST.csv` and `AUDIT_REPORT.txt`.

`MANIFEST.csv` has the columns `split, new_image, new_mask, source, size, md5, group, old_image, old_mask`,
so every file can be traced back to its source.

## Content

| | train | val | test |
|---|---|---|---|
| real | 2961 | 766 | 767 |
| synthetic | 7000 | 1500 | 1500 |
| real 1280x1024 | 198 | 170 | 171 |
| real 664x504 | 2676 | 578 | 582 |
| real 608x440 | 87 | 18 | 14 |

## Checks

- `tools/verify_final.py --ctx docker_context`: files exist, masks fit their image and are binary and not empty,
  no identical photo across splits, real = .jpg and synthetic = .png, real-only is a subset, manifest matches the splits.
- `tools/compare_masks_to_json.py`: every real mask equals a fresh mask from its original JSON file.
- `tools/regroup_splits.py --report_only`: share of val/test photos with a look-alike in train (0.0% up to RMS 6).
- Overlay pictures of the mask outline on random images of every size group (`analysis/size_sheets.py`).

## Rebuilding

The inputs of `make_clean_dataset.py` are the old split files and the original image and mask folders. They are not
part of the repository (see `docs/HANDOVER.md`). The final build used:

```
python tools/make_clean_dataset.py --context_dir docker_context --out clean_dataset --exclude_size none --decon_thr 6
```
