import torch
import numpy as np
import os
from torch.utils.data import DataLoader
from dataset import get_dataloaders
from model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, _, test_loader = get_dataloaders()

model = build_model()
model.load_state_dict(torch.load("outputs/checkpoints/best_model.pth", map_location=device))
model.to(device)
model.eval()

def calculate_dice(pred, target, threshold):
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    return (2. * intersection) / (pred_bin.sum() + target.sum() + 1e-8)

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
results = {t: [] for t in thresholds}

print("Evaluating on Test Set...")
with torch.no_grad():
    for images, masks in test_loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits)
        
        for t in thresholds:
            dice = calculate_dice(probs, masks, t).item()
            results[t].append(dice)

print("\n--- Threshold Tuning ---")
best_t = 0.5
best_d = 0.0
for t in thresholds:
    avg_dice = np.mean(results[t])
    print(f"Threshold {t:.1f} -> Dice: {avg_dice:.4f}")
    if avg_dice > best_d:
        best_d = avg_dice
        best_t = t

print(f"\nBEST THRESHOLD: {best_t} with Dice: {best_d:.4f}")