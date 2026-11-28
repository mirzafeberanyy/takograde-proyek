import torchvision.models as models
import os

print("[STAGE] Downloading MobileNetV3-Small weights...")
m1 = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
print("[OK] MobileNetV3-Small downloaded successfully.")

print("[STAGE] Downloading EfficientNet-B0 weights...")
m2 = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
print("[OK] EfficientNet-B0 downloaded successfully.")
