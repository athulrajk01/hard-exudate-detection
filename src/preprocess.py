"""
preprocess.py (OPTIMIZED)
-------------------------
Preprocessing pipeline for hard exudate detection on IDRiD dataset.

Speed fix: Downscale large images before Hough circle detection,
then operate on resized images throughout.
"""

import cv2
import numpy as np
import os
from glob import glob
from tqdm import tqdm


# ---------- Paths ----------
RAW_IMAGES = "data/raw/images"
RAW_MASKS  = "data/raw/masks"
OUT_IMAGES = "data/processed/images"
OUT_MASKS  = "data/processed/masks"

os.makedirs(OUT_IMAGES, exist_ok=True)
os.makedirs(OUT_MASKS,  exist_ok=True)

TARGET_SIZE = 2048 # final output size


# ---------- Helpers ----------

def crop_fundus(img, mask, pad=10):
    """Crop both image and mask using bounding box from img."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, mask
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    x = max(0, x - pad); y = max(0, y - pad)
    w = min(img.shape[1] - x, w + 2 * pad)
    h = min(img.shape[0] - y, h + 2 * pad)
    return img[y:y + h, x:x + w], mask[y:y + h, x:x + w]


def apply_clahe(img):
    """CLAHE on LAB's L channel."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def mask_optic_disc(img):
    """Detect optic disc via Hough on a downscaled image."""
    h, w = img.shape[:2]
    # Downscale to speed up Hough
    scale = 512 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 1.5)

    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=gray.shape[0] // 2,
        param1=50, param2=30,
        minRadius=gray.shape[0] // 14,
        maxRadius=gray.shape[0] // 4,
    )

    if circles is not None:
        circles = np.uint16(np.around(circles))
        best = max(circles[0], key=lambda c: c[2])
        # Scale circle coords back to full-size img
        x = int(best[0] / scale)
        y = int(best[1] / scale)
        r = int(best[2] / scale)
        cv2.circle(img, (x, y), int(r * 1.15), (0, 0, 0), -1)
    return img


# ---------- Main ----------

def main():
    image_paths = sorted(glob(os.path.join(RAW_IMAGES, "*.jpg")))
    print(f"Found {len(image_paths)} raw images.\n")

    for img_path in tqdm(image_paths, desc="Preprocessing"):
        name = os.path.basename(img_path).replace(".jpg", "")
        mask_path = os.path.join(RAW_MASKS, f"{name}_EX.tif")

        if not os.path.exists(mask_path):
            continue

        img  = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue

        # 1. Crop with a single bounding box
        img, mask = crop_fundus(img, mask)

        # 2. Resize FIRST (big speedup)
        img  = cv2.resize(img,  (TARGET_SIZE, TARGET_SIZE),
                          interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (TARGET_SIZE, TARGET_SIZE),
                          interpolation=cv2.INTER_NEAREST)

        # 3. CLAHE on the already-small image (fast)
        img = apply_clahe(img)

        # 4. Optic disc masking on small image (fast)
        img = mask_optic_disc(img)

        # 5. Save
        cv2.imwrite(os.path.join(OUT_IMAGES, f"{name}.jpg"), img)
        cv2.imwrite(os.path.join(OUT_MASKS,  f"{name}.png"), mask)

    print("\n✅ Preprocessing complete.")
    print(f"   Processed images: {len(os.listdir(OUT_IMAGES))}")
    print(f"   Processed masks : {len(os.listdir(OUT_MASKS))}")


if __name__ == "__main__":
    main()