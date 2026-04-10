# gradcam_test.py

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
from src.model import HybridModel
from config import *

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Load Model
# =========================
MODEL_PATH = "models/hybrid_50_epochs.pth"

model = HybridModel(NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

print("✅ Model loaded")

# =========================
# Image Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# Class Labels
# =========================
classes = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# =========================
# Load Image
# =========================
image_path = "00e4ddff966a.png"   # 🔥 your image
orig_image = cv2.imread(image_path)
orig_image = cv2.resize(orig_image, (IMG_SIZE, IMG_SIZE))

image = Image.open(image_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

# =========================
# Hook for Grad-CAM
# =========================
features = []
gradients = []

def forward_hook(module, input, output):
    features.append(output)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

# 🔥 Hook last convolution layer of EfficientNet
target_layer = model.effnet.features[-1]
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)

# =========================
# Forward Pass
# =========================
output = model(input_tensor)
pred_class = torch.argmax(output, dim=1).item()

print("Predicted:", classes[pred_class])

# =========================
# Backward Pass
# =========================
model.zero_grad()
output[0, pred_class].backward()

# =========================
# Grad-CAM Calculation
# =========================
grads = gradients[0]
fmap = features[0]

weights = torch.mean(grads, dim=(2,3), keepdim=True)
cam = torch.sum(weights * fmap, dim=1).squeeze()

cam = F.relu(cam)
cam = cam.cpu().detach().numpy()

# Normalize
cam = cam - cam.min()
cam = cam / cam.max()

# Resize heatmap
cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

# Convert to heatmap
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

# Overlay on original image
superimposed = cv2.addWeighted(orig_image, 0.6, heatmap, 0.4, 0)

# Save result
cv2.imwrite("gradcam_output.jpg", superimposed)

print("✅ Grad-CAM saved as gradcam_output.jpg")