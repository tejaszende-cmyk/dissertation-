# test_all.py

import os
import torch
import pandas as pd
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from config import *
from src.model import HybridModel


# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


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
# Transform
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
# Test Dataset (No Labels)
# =========================
class TestDataset(Dataset):
    def __init__(self, csv_path, image_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.loc[idx, "id_code"]
        img_path = os.path.join(self.image_dir, img_id + ".png")

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, img_id


# =========================
# Load Test Data
# =========================
test_dataset = TestDataset(
    csv_path="data/test.csv",
    image_dir="data/test_images",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)


# =========================
# Generate Predictions
# =========================
all_ids = []
all_preds = []

with torch.no_grad():
    for images, img_ids in test_loader:
        images = images.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        all_ids.extend(img_ids)
        all_preds.extend(preds)


# =========================
# Create Submission File
# =========================
submission = pd.DataFrame({
    "id_code": all_ids,
    "diagnosis": all_preds
})

submission.to_csv("test_submission.csv", index=False)

print("✅ Submission file saved as test_submission.csv")