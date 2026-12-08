import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from torchvision import transforms
from model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model()
model.load_state_dict(torch.load("outputs/checkpoints/best_model.pth", map_location=device))
model.to(device)

# Find one image from the test set
test_dir = "data/patches/test/images/"
sample_img_name = os.listdir(test_dir)[2] # Change 10 to view different images
img_path = os.path.join(test_dir, sample_img_name)

img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (512, 512))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
img_tensor = transform(img_resized).unsqueeze(0).to(device)

model.train() # Enable dropout for uncertainty
preds = []
with torch.no_grad():
    for _ in range(15):
        logits = model(img_tensor)
        preds.append(torch.sigmoid(logits).cpu().numpy()[0, 0])

preds = np.array(preds)
mean_pred = np.mean(preds, axis=0)
uncertainty = np.var(preds, axis=0)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img_resized); axes[0].set_title("Original Image"); axes[0].axis("off")
axes[1].imshow(mean_pred, cmap="gray"); axes[1].set_title("Prediction"); axes[1].axis("off")

heatmap = cv2.applyColorMap((uncertainty * 255 * 5).astype(np.uint8), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img_rgb, 0.6, heatmap, 0.4, 0)
axes[2].imshow(overlay); axes[2].set_title("Uncertainty (Red = Unsure)"); axes[2].axis("off")

plt.tight_layout()
plt.savefig("outputs/uncertainty_plot.png")
plt.show()
print("Saved plot to outputs/uncertainty_plot.png")