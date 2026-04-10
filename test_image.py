# test_image.py

import torch
from torchvision import transforms
from PIL import Image
from src.model import HybridModel   # or your model
from config import *

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Load Model
# =========================
MODEL_PATH = "models/hybrid_50_epochs.pth"   # change if needed

model = HybridModel(NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

print("✅ Model loaded")

# =========================
# Transform (IMPORTANT)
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
image_path = "00e4ddff966a.png"   # 🔥 put your external image here

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# =========================
# Prediction
# =========================
with torch.no_grad():
    outputs = model(image)
    probs = torch.softmax(outputs, dim=1)

    pred_class = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred_class].item()

print("\n🔍 Prediction:")
print("Class:", classes[pred_class])
print("Confidence:", round(confidence * 100, 2), "%")