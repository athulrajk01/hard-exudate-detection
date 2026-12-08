"""
train.py (v3 - fixed indentation)
"""

import os
import csv
import time
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from model   import build_model, DiceBCELoss
from dataset import get_dataloaders


# ---------- Config ----------
BATCH_SIZE   = 4
EPOCHS       = 60
LR           = 5e-4
WEIGHT_DECAY = 1e-4
CKPT_DIR     = "outputs/checkpoints"
LOG_PATH     = "outputs/train_log.csv"
PATIENCE     = 15

os.makedirs(CKPT_DIR, exist_ok=True)


@torch.no_grad()
def best_dice(logits, targets, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6), eps=1e-6):
    probs = torch.sigmoid(logits)
    scores = []
    for t in thresholds:
        preds = (probs > t).float()
        inter = (preds * targets).sum()
        d = (2. * inter + eps) / (preds.sum() + targets.sum() + eps)
        scores.append(d.item())
    return max(scores), scores


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    loop = tqdm(loader, desc="  train", leave=False)
    for imgs, masks in loop:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        d, _ = best_dice(logits, masks)
        total_dice += d
        loop.set_postfix(loss=f"{loss.item():.4f}", dice=f"{d:.4f}")
    n = len(loader)
    return total_loss / n, total_dice / n


@torch.no_grad()
def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    threshold_sums = np.zeros(5)
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        total_loss += criterion(logits, masks).item()
        d, per_thr = best_dice(logits, masks)
        total_dice += d
        threshold_sums += np.array(per_thr)
    n = len(loader)
    avg_dice_per_thr = threshold_sums / n
    return total_loss / n, total_dice / n, avg_dice_per_thr


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, _ = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"Train: {len(train_loader.dataset)} patches, "
          f"{len(train_loader)} batches")
    print(f"Val  : {len(val_loader.dataset)} patches, "
          f"{len(val_loader)} batches")

    model = build_model().to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    criterion = DiceBCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        
    best_dice_val = 0.0
    best_epoch    = 0
    no_improve    = 0

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        t0 = time.time()

        tr_loss, tr_dice = train_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_dice, per_thr = validate_epoch(
            model, val_loader, criterion, device)

        scheduler.step()
        dt = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        print(f"  train loss={tr_loss:.4f}  dice={tr_dice:.4f}")
        print(f"  val   loss={val_loss:.4f}  dice(best)={val_dice:.4f}")
        print(f"  dice@0.2={per_thr[0]:.3f}  @0.3={per_thr[1]:.3f}  "
              f"@0.4={per_thr[2]:.3f}  @0.5={per_thr[3]:.3f}  @0.6={per_thr[4]:.3f}")
        print(f"  lr={cur_lr:.2e}  time={dt:.1f}s")

        with open(LOG_PATH, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, tr_loss, tr_dice, val_loss, val_dice,
                 *per_thr.tolist(), cur_lr, dt])

            if val_dice > best_dice_val:
                best_dice_val = val_dice
                best_epoch    = epoch
                no_improve    = 0
                torch.save(model.state_dict(),
                           os.path.join(CKPT_DIR, "best_model.pth"))
                print(f"  Best model saved (val_dice={val_dice:.4f})")
            else:
                no_improve += 1
                print(f"  (no improvement for {no_improve} epochs)")

        torch.save(model.state_dict(),
                   os.path.join(CKPT_DIR, "last_model.pth"))

        if no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")     
            break

    print(f"\nDone. Best val_dice = {best_dice_val:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()   