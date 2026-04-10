# evaluate.py

import torch
from sklearn.metrics import classification_report, confusion_matrix
from config import *
from src.dataset import get_dataloaders
from src.model import HybridModel


# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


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
# Load Data
# =========================
train_loader, val_loader, test_loader = get_dataloaders(
    csv_path=DATA_CSV,
    image_dir=IMAGE_DIR,
    batch_size=BATCH_SIZE,
    img_size=IMG_SIZE
)


# =========================
# Evaluate on Validation
# =========================
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())


# =========================
# Results
# =========================
accuracy = sum([p == t for p, t in zip(all_preds, all_labels)]) / len(all_labels)

print("\n📊 Validation Accuracy:", round(accuracy, 4))
print("\n📊 Classification Report:\n")
print(classification_report(all_labels, all_preds, digits=4))

print("\n📌 Confusion Matrix:\n")
print(confusion_matrix(all_labels, all_preds))