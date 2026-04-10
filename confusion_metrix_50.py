# confusion_heatmap.py

import os
import torch
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from config import *
from src.dataset import get_dataloaders
from src.model import HybridModel


# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Load Model (Change Epoch Here)
# =========================
EPOCH_USED = 50
MODEL_PATH = f"models/hybrid_{EPOCH_USED}_epochs.pth"

model = HybridModel(NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# =========================
# Load Validation Data
# =========================
train_loader, val_loader, test_loader = get_dataloaders(
    csv_path=DATA_CSV,
    image_dir=IMAGE_DIR,
    batch_size=BATCH_SIZE,
    img_size=IMG_SIZE
)

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)

# =========================
# Plot Heatmap
# =========================
os.makedirs("models", exist_ok=True)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix Heatmap ({EPOCH_USED} epochs)")
plt.savefig(f"models/confusion_matrix_{EPOCH_USED}.png")
plt.close()

print("✅ Confusion matrix heatmap saved.")