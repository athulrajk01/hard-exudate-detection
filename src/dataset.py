"""
dataset.py
----------
PyTorch Dataset and DataLoader for exudate patches.

Loads 256x256 patch PNGs from data/patches/{split}/,
applies light augmentations on train split,
returns (image_tensor, mask_tensor) ready for GPU.
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from glob import glob
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ---------- Augmentations ----------
# Applied to BOTH image and mask (albumentations syncs them).
TRAIN_TRANSFORMS = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(
        brightness_limit=0.15, contrast_limit=0.15, p=0.4
    ),
    A.GaussNoise(p=0.2),    A.RandomResizedCrop(size=(512, 512), scale=(0.8, 1.0), p=0.5),
    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
])

VAL_TRANSFORMS = None   # no augmentation for val/test


# ---------- Dataset ----------
class ExudateDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir  = masks_dir
        self.transform  = transform

        self.image_paths = sorted(glob(os.path.join(images_dir, "*.png")))
        self.mask_paths  = [
            os.path.join(masks_dir, os.path.basename(p))
            for p in self.image_paths
        ]

        # Sanity check: every image must have a matching mask
        missing = [m for m in self.mask_paths if not os.path.exists(m)]
        if missing:
            raise RuntimeError(f"{len(missing)} masks missing for images in {images_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load (BGR for cv2, convert to RGB for consistency)
        img  = cv2.imread(self.image_paths[idx])
        img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        # Normalize: img to [0,1], mask to {0,1}
        img  = img.astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.float32)

        # Apply augmentations (image + mask together)
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img  = augmented["image"]
            mask = augmented["mask"]

        # Convert to tensors: image (C,H,W), mask (1,H,W)
        img  = torch.from_numpy(img).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).unsqueeze(0).float()

        return img, mask


# ---------- DataLoader factory ----------
def get_dataloaders(batch_size=16, num_workers=0):
    """
    Returns (train_loader, val_loader, test_loader).
    num_workers=0 is safest on Windows (avoids multiprocessing issues).
    """
    base = "data/patches"

    train_ds = ExudateDataset(
        f"{base}/train/images", f"{base}/train/masks",
        transform=TRAIN_TRANSFORMS,
    )
    val_ds = ExudateDataset(
        f"{base}/val/images", f"{base}/val/masks",
        transform=VAL_TRANSFORMS,
    )
    test_ds = ExudateDataset(
        f"{base}/test/images", f"{base}/test/masks",
        transform=VAL_TRANSFORMS,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# ---------- Quick test when run directly ----------
if __name__ == "__main__":
    print("Building dataloaders...")
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=16)

    print(f"Train batches: {len(train_loader)}  "
          f"({len(train_loader.dataset)} patches)")
    print(f"Val   batches: {len(val_loader)}  "
          f"({len(val_loader.dataset)} patches)")
    print(f"Test  batches: {len(test_loader)}  "
          f"({len(test_loader.dataset)} patches)")

    # Grab one batch and check shapes
    imgs, masks = next(iter(train_loader))
    print(f"\nOne train batch:")
    print(f"  images shape: {imgs.shape}  dtype={imgs.dtype}")
    print(f"  masks  shape: {masks.shape}  dtype={masks.dtype}")
    print(f"  img  value range: [{imgs.min():.3f}, {imgs.max():.3f}]")
    print(f"  mask value range: [{masks.min():.3f}, {masks.max():.3f}]")
    print(f"  batch positive pixel fraction: "
          f"{masks.mean().item() * 100:.2f}%")