"""
patchify.py
-----------
Slice processed 1024x1024 images into 256x256 patches.

Output:
    data/patches/train/images/*.png
    data/patches/train/masks/*.png
    data/patches/val/images/*.png
    data/patches/val/masks/*.png
    data/patches/test/images/*.png
    data/patches/test/masks/*.png
"""

import cv2
import numpy as np
import os
from glob import glob
from tqdm import tqdm

# ---------- Config ----------
PROCESSED_IMAGES = "data/processed/images"
PROCESSED_MASKS  = "data/processed/masks"

OUT_DIR = "data/patches"

PATCH_SIZE = 512
STRIDE     = 384        # 25% overlap (less overlap = fewer, larger patches)        # 50% overlap
MIN_POS_PIX = 50        # minimum exudate pixels to keep a "positive" patch
SAVE_NEG_RATIO = 0.3      # save 30% of patches as background (negative samples)

# ---------- Train / Val / Test split (by image ID) ----------
# IDRiD: 01-54 = training set, 55-81 = testing set
VAL_IDS = set(range(49, 55))   # use last 6 training images for validation

def image_id_from_name(name):
    """Extract integer ID from a filename like 'IDRiD_07' -> 7."""
    try:
        return int(name.split("_")[1])
    except (IndexError, ValueError):
        return -1


def setup_dirs():
    for split in ["train", "val", "test"]:
        os.makedirs(f"{OUT_DIR}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUT_DIR}/{split}/masks",  exist_ok=True)


def slice_image(img, mask, name, split, stats):
    """Slice one image/mask pair and save patches."""
    h, w = img.shape[:2]
    patch_id = 0

    for y in range(0, h - PATCH_SIZE + 1, STRIDE):
        for x in range(0, w - PATCH_SIZE + 1, STRIDE):
            img_p = img[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            msk_p = mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

            pos_pixels = int(np.sum(msk_p > 0))

            # Filter: keep positives and a fraction of negatives
            keep = (pos_pixels >= MIN_POS_PIX) or \
                   (pos_pixels == 0 and np.random.rand() < SAVE_NEG_RATIO)

            if not keep:
                continue

            out_name = f"{name}_{y}_{x}.png"
            cv2.imwrite(f"{OUT_DIR}/{split}/images/{out_name}", img_p)
            cv2.imwrite(f"{OUT_DIR}/{split}/masks/{out_name}",  msk_p)

            patch_id += 1
            if pos_pixels >= MIN_POS_PIX:
                stats[split]["pos"] += 1
            else:
                stats[split]["neg"] += 1

    return patch_id


def main():
    setup_dirs()

    image_paths = sorted(glob(os.path.join(PROCESSED_IMAGES, "*.jpg")))
    print(f"Found {len(image_paths)} processed images.\n")

    stats = {s: {"pos": 0, "neg": 0, "imgs": 0} for s in ["train", "val", "test"]}

    for img_path in tqdm(image_paths, desc="Patchifying"):
        name = os.path.basename(img_path).replace(".jpg", "")
        mask_path = os.path.join(PROCESSED_MASKS, f"{name}.png")

        if not os.path.exists(mask_path):
            print(f"[SKIP] No mask for {name}")
            continue

        img  = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue

        img_id = image_id_from_name(name)
        if img_id in VAL_IDS:
            split = "val"
        elif img_id <= 54:
            split = "train"
        else:
            split = "test"

        slice_image(img, mask, name, split, stats)
        stats[split]["imgs"] += 1

    # ---------- Summary ----------
    print("\n" + "=" * 55)
    print("Patch statistics")
    print("=" * 55)
    for split in ["train", "val", "test"]:
        s = stats[split]
        total = s["pos"] + s["neg"]
        print(f"{split:5s}  images={s['imgs']:3d}  "
              f"patches={total:5d}  (pos={s['pos']}, neg={s['neg']})")

    # ---------- Verify on disk ----------
    print("\nOn-disk counts:")
    for split in ["train", "val", "test"]:
        n_img = len(os.listdir(f"{OUT_DIR}/{split}/images"))
        n_msk = len(os.listdir(f"{OUT_DIR}/{split}/masks"))
        print(f"  {split:5s}  images={n_img:5d}  masks={n_msk:5d}")


if __name__ == "__main__":
    main()