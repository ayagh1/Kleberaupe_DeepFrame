"""
dataset.py
----------
PyTorch Dataset for glue-bead binary segmentation. Reads (image, mask) pairs
from a manifest CSV (columns: image_path, mask_path, source) produced by
split_dataset.py, and applies training-time augmentation.

Augmentation is intentionally conservative for an industrial fixed-camera
setup (small rotation/shift/brightness jitter) rather than aggressive
transforms, following common practice for fixed-rig inspection data.
"""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def imread_unicode_safe(path: str, flags) -> np.ndarray:
    """cv2.imread() fails silently (returns None) on file paths containing
    non-ASCII characters (e.g. German umlauts like 'ä') on Windows, because
    it opens the file using a narrow (non-Unicode) code path internally.
    Reading the raw bytes ourselves and decoding with cv2.imdecode sidesteps
    that entirely and works with any Unicode filename."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError(f"Could not decode image: {path} (file may be corrupted)")
    return image


def build_transforms(img_size: int, train: bool) -> A.Compose:
    if train:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.3),
            A.Affine(translate_percent=0.05, rotate=(-5, 5), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class GlueSegDataset(Dataset):
    def __init__(self, manifest_csv: str, img_size: int = 512, train: bool = True):
        self.df = pd.read_csv(manifest_csv)
        self.transform = build_transforms(img_size, train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = imread_unicode_safe(row["image_path"], cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = imread_unicode_safe(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.float32)  # binarize to 0/1

        augmented = self.transform(image=image, mask=mask)
        image_t = augmented["image"]
        mask_t = augmented["mask"].float()

        return image_t, mask_t, row.get("source", "unknown")