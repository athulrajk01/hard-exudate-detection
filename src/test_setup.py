import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
from glob import glob

print("=" * 50)
print("Environment Check")
print("=" * 50)
print(f"PyTorch version: {torch.__version__}")
print(f"OpenCV version: {cv2.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print("=" * 50)

# Check dataset
img_files = glob("data/raw/images/*.jpg")
mask_files = glob("data/raw/masks/*.tif")
print(f"Images found: {len(img_files)}")
print(f"Masks found: {len(mask_files)}")

if len(img_files) == 0:
    print("\n[INFO] Dataset not downloaded yet - that's fine for now")
else:
    print("\n[SUCCESS] Dataset ready")

# Test model creation
print("\nTesting model creation...")
model = smp.Unet(
       encoder_name="efficientnet-b0",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1
)
total_params = sum(p.numel() for p in model.parameters())
print(f"[SUCCESS] Model built with {total_params/1e6:.2f}M parameters")

# Move model to GPU and test a forward pass
if torch.cuda.is_available():
    model = model.cuda()
    dummy_input = torch.randn(1, 3, 256, 256).cuda()
    with torch.no_grad():
        output = model(dummy_input)
    print(f"[SUCCESS] GPU forward pass OK. Output shape: {output.shape}")
    print(f"GPU memory allocated: {torch.cuda.memory_allocated()/1e6:.1f} MB")