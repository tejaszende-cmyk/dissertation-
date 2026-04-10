#!/usr/bin/env python
# coding: utf-8

# In[1]:




# In[2]:

# In[3]:


# =========================
# CELL 1: IMPORTS & CONFIG
# =========================

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC

# -------------------------
# GLOBAL CONFIG
# -------------------------
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16        # RTX 3050 safe
NUM_CLASSES = 5
EPOCHS = 10            # initial (we will tune later)
LR = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
inputs = inputs.to(device)
labels = labels.to(device)

# -------------------------
# REPRODUCIBILITY
# -------------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("Using device:", DEVICE)


# In[4]:


# =========================================================
# APTOS 2019 — FINAL EXTRACTION TO D DRIVE
# =========================================================

import os
import zipfile
from tqdm import tqdm

ZIP_FILE = "aptos2019-blindness-detection (1).zip"
EXTRACT_DIR = r"D:\aptos2019-blindness-detection"

print("🔍 ZIP exists:", os.path.exists(ZIP_FILE))
print("📂 Target directory:", EXTRACT_DIR)

if not os.path.exists(EXTRACT_DIR):
    os.makedirs(EXTRACT_DIR, exist_ok=True)

print("📦 Extracting to D: drive (do NOT interrupt)...")

with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
    for member in tqdm(zip_ref.infolist(), desc="Extracting"):
        zip_ref.extract(member, EXTRACT_DIR)

print("✅ Extraction completed successfully to D: drive")


# In[5]:


import os

BASE_DIR = r"D:\aptos2019-blindness-detection"

assert os.path.exists(BASE_DIR), "Dataset not found"
print("Dataset path locked ✔")


# In[6]:


# =========================================================
# CELL: LOAD APTOS CSV & MULTICLASS AUDIT
# =========================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH = r"D:\aptos2019-blindness-detection\train.csv"

# Load CSV
df = pd.read_csv(CSV_PATH)

print("Total samples:", len(df))
print("\nFirst 5 rows:")
display(df.head())

# Verify required columns
assert "id_code" in df.columns, "Missing id_code column"
assert "diagnosis" in df.columns, "Missing diagnosis column"

# Class distribution
class_counts = df["diagnosis"].value_counts().sort_index()

print("\nClass distribution (full dataset):")
display(class_counts)

# Plot distribution
plt.figure(figsize=(8,4))
sns.barplot(x=class_counts.index, y=class_counts.values)
plt.title("APTOS Class Distribution (Multiclass DR)")
plt.xlabel("DR Class (0–4)")
plt.ylabel("Number of Images")
plt.grid(True)
plt.show()


# In[7]:


# =========================================================
# CELL: STRATIFIED TRAIN / VAL / TEST SPLIT
# =========================================================

from sklearn.model_selection import train_test_split

# Base dataframe already loaded as `df`
# Columns: id_code, diagnosis

# First split: Train (70%) + Temp (30%)
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["diagnosis"],
    random_state=42
)

# Second split: Validation (15%) + Test (15%)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["diagnosis"],
    random_state=42
)

print("Train size:", len(train_df))
print("Validation size:", len(val_df))
print("Test size:", len(test_df))


# In[8]:


# =========================================================
# CELL: VERIFY SPLIT DISTRIBUTION
# =========================================================

import pandas as pd
import matplotlib.pyplot as plt

split_dist = pd.DataFrame({
    "Train": train_df["diagnosis"].value_counts(),
    "Validation": val_df["diagnosis"].value_counts(),
    "Test": test_df["diagnosis"].value_counts()
}).fillna(0).astype(int)

display(split_dist.sort_index())

# Visual comparison
split_dist.sort_index().plot(kind="bar", figsize=(10,5))
plt.title("Class Distribution After Stratified Split")
plt.xlabel("DR Class")
plt.ylabel("Number of Samples")
plt.grid(True)
plt.show()


# In[9]:


# =========================================================
# CELL: CUSTOM APTOS DATASET
# =========================================================

from torch.utils.data import Dataset
from PIL import Image

class AptosDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.loc[idx, "id_code"]
        label = int(self.df.loc[idx, "diagnosis"])

        img_path = os.path.join(self.image_dir, img_id + ".png")
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# In[10]:


# =========================================================
# CELL: IMAGE TRANSFORMS
# =========================================================

from torchvision import transforms

IMG_SIZE = 224

train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# In[11]:


# =========================================================
# RECREATE DATASETS (MUST RUN BEFORE DATALOADERS)
# =========================================================

IMAGE_DIR = r"D:\aptos2019-blindness-detection\train_images"

train_ds = AptosDataset(train_df, IMAGE_DIR, transform=train_tfms)
val_ds   = AptosDataset(val_df, IMAGE_DIR, transform=eval_tfms)
test_ds  = AptosDataset(test_df, IMAGE_DIR, transform=eval_tfms)

print("Datasets created ✔")


# In[12]:


# =========================================================
# FIXED DATA LOADERS (WINDOWS SAFE)
# =========================================================

train_loader = DataLoader(
    train_ds,
    batch_size=8,
    shuffle=True,
    num_workers=0,      # 🔥 IMPORTANT FIX
    pin_memory=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=8,
    shuffle=False,
    num_workers=0,      # 🔥 IMPORTANT FIX
    pin_memory=True
)

test_loader = DataLoader(
    test_ds,
    batch_size=8,
    shuffle=False,
    num_workers=0,      # 🔥 IMPORTANT FIX
    pin_memory=True
)

print("Data loaders (Windows-safe) ready ✔")


# In[13]:


def __getitem__(self, idx):
    img_id = self.df.loc[idx, "id_code"]
    label = int(self.df.loc[idx, "diagnosis"])
    img_path = os.path.join(self.image_dir, img_id + ".png")

    try:
        image = Image.open(img_path)
        image = image.convert("RGB")
    except:
        image = Image.new("RGB", (224, 224))

    if self.transform:
        image = self.transform(image)

    return image, label


# In[14]:


def train_cnn(model, train_loader, val_loader, epochs):
    model.train()

    for epoch in range(epochs):
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    final_accuracy = correct / total
    return final_accuracy


# In[15]:


import torch
import torch.nn as nn

# -------- Device --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------- CNN Model --------
class BaselineCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(BaselineCNN, self).__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),

            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# -------- Model Init --------
cnn = BaselineCNN(num_classes=5).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3)

print("Baseline CNN ready on", device)


# In[16]:


print(BaselineCNN)


# In[17]:


def train_cnn(model, train_loader, val_loader, epochs=10):
    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                val_loss += criterion(model(x), y).item()

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss/len(val_loader):.4f}"
        )


# In[18]:


from tqdm import tqdm

def train_cnn(model, train_loader, val_loader, epochs):
    model.train()

    for epoch in range(epochs):
        print(f"\n🔥 Epoch {epoch+1}/{epochs}")

        correct = 0
        total = 0

        loop = tqdm(train_loader, leave=True)

        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_postfix(loss=loss.item())

        acc = correct / total
        print(f"✅ Training Accuracy: {acc:.4f}")

    return acc


# In[19]:


def train_cnn(model, train_loader, val_loader, epochs=10):
    train_acc_list = []
    val_acc_list = []

    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = correct / total
        train_acc_list.append(train_acc)

    return train_acc_list[-1]   # 🔥 FINAL accuracy


# In[20]:


import torch
import torch.nn as nn
from torchvision import models
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# In[ ]:


epoch_list = [10, 30, 50, 80, 100]
accuracy_list = []

for ep in epoch_list:
    print(f"\n🔥 Training CNN for {ep} epochs")

    cnn = BaselineCNN(num_classes=5).to(device)   # ✅ CORRECT CLASS NAME
    optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001)

    final_acc = train_cnn(
        cnn,
        train_loader,
        val_loader,
        epochs=ep
    )

    accuracy_list.append(final_acc)

    print(f"✅ Final Accuracy @ {ep} epochs: {final_acc:.4f}")


# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(epoch_list, accuracy_list, marker='o', linewidth=2)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Epoch vs Accuracy (Baseline CNN)")
plt.grid(True)
plt.show()


# In[ ]:


import torch
import torch.nn as nn
from torchvision import models
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


# In[ ]:


# Load pretrained EfficientNet-B3
effnet = models.efficientnet_b3(
    weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
)

# Replace classifier for 5-class DR
in_features = effnet.classifier[1].in_features
effnet.classifier[1] = nn.Linear(in_features, 5)

effnet = effnet.to(DEVICE)

print("EfficientNet-B3 loaded and modified")


# In[20]:


# Freeze feature extractor
for param in effnet.features.parameters():
    param.requires_grad = False


# In[21]:


criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    effnet.classifier.parameters(),
    lr=1e-3
)


# In[22]:


def train_effnet(model, train_loader, val_loader, epochs):
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                val_loss += criterion(model(x), y).item()

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss: {train_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss/len(val_loader):.4f}",
            flush=True
        )
train_effnet(effnet, train_loader, val_loader, epochs=10)


# In[ ]:


# =========================================================
# STEP 1: COMPUTE SMOOTHED CLASS WEIGHTS (IMPORTANT FIX)
# =========================================================
import numpy as np
import torch


class_counts = train_df["diagnosis"].value_counts().sort_index().values.astype(float)

# Smooth (sqrt) weighting to avoid accuracy collapse
weights = np.sqrt(class_counts.max() / class_counts)

# Normalize weights
weights = weights / weights.sum() * len(weights)

weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

print("Class counts:", class_counts)
print("Using class weights:", weights)


# =========================================================
# STEP 2: APPLY WEIGHTED LOSS
# =========================================================
criterion = torch.nn.CrossEntropyLoss(weight=weights)


# =========================================================
# STEP 3: LOW LEARNING RATE OPTIMIZER (STABLE TRAINING)
# =========================================================
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, effnet.parameters()),
    lr=5e-5
)


# =========================================================
# STEP 4: FINE-TUNE MODEL (DO NOT RETRAIN FROM SCRATCH)
# =========================================================
train_effnet(
    effnet,
    train_loader,
    val_loader,
    epochs=10
)


# =========================================================
# STEP 5: FINAL EVALUATION ON TEST SET
# =========================================================
from sklearn.metrics import classification_report

effnet.eval()
preds, trues = [], []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        out = effnet(x)
        preds.extend(torch.argmax(out, 1).cpu().numpy())
        trues.extend(y.numpy())

print(classification_report(trues, preds, digits=4))


# In[25]:


from sklearn.metrics import classification_report
effnet.eval()
preds, trues = [], []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        preds.extend(torch.argmax(effnet(x), 1).cpu().numpy())
        trues.extend(y.numpy())

print(classification_report(trues, preds, digits=4))


# In[26]:


# =========================================================
# ALGORITHM-3: EFFICIENTNET FEATURES + SVM CLASSIFIER
# =========================================================
# Purpose:
# - Compare deep softmax vs classical ML
# - Often improves minority-class recall
# - Mandatory for PhD/Q1 comparison
# =========================================================


# =========================
# CELL 1: FREEZE EFFICIENTNET AS FEATURE EXTRACTOR
# =========================
import torch
import numpy as np

effnet.eval()

# Remove final classifier → keep feature extractor only
feature_extractor = effnet.features
feature_extractor = feature_extractor.to(DEVICE)

for p in feature_extractor.parameters():
    p.requires_grad = False

print("EfficientNet frozen as feature extractor")


# =========================
# CELL 2: FEATURE EXTRACTION FUNCTION
# =========================
def extract_features(dataloader, model):
    features = []
    labels = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(DEVICE)

            f = model(x)
            f = torch.nn.functional.adaptive_avg_pool2d(f, 1)
            f = f.view(f.size(0), -1)

            features.append(f.cpu().numpy())
            labels.append(y.numpy())

    return np.vstack(features), np.hstack(labels)


# =========================
# CELL 3: EXTRACT TRAIN / TEST FEATURES
# =========================
X_train, y_train = extract_features(train_loader, feature_extractor)
X_test, y_test   = extract_features(test_loader, feature_extractor)

print("Feature shapes:")
print("Train:", X_train.shape)
print("Test :", X_test.shape)


# =========================
# CELL 4: FEATURE SCALING (MANDATORY FOR SVM)
# =========================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)


# =========================
# CELL 5: TRAIN MULTICLASS SVM
# =========================
from sklearn.svm import SVC

svm = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    class_weight="balanced"  # VERY IMPORTANT
)

svm.fit(X_train, y_train)

print("SVM training completed")


# =========================
# CELL 6: EVALUATE SVM
# =========================
from sklearn.metrics import classification_report

svm_preds = svm.predict(X_test)

print(classification_report(y_test, svm_preds, digits=4))



# In[ ]:


# =========================================================
# GENERIC MODEL EVALUATION FUNCTION
# =========================================================

from sklearn.metrics import accuracy_score, f1_score

def evaluate_model(model, dataloader, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            outputs = model(x)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(y.numpy())

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    return accuracy, macro_f1
# =========================
# CNN METRICS
# =========================

cnn_acc, cnn_macro_f1 = evaluate_model(cnn, test_loader, DEVICE)

print("CNN Accuracy:", cnn_acc)
print("CNN Macro-F1:", cnn_macro_f1)

# =========================
# EFFICIENTNET METRICS
# =========================

eff_acc, eff_macro_f1 = evaluate_model(effnet, test_loader, DEVICE)

print("EfficientNet Accuracy:", eff_acc)
print("EfficientNet Macro-F1:", eff_macro_f1)


# In[ ]:


# =========================
# COMPARISON TABLE
# =========================

import pandas as pd

results_df = pd.DataFrame({
    "Model": ["CNN", "EfficientNet-B3"],
    "Accuracy": [cnn_acc, eff_acc],
    "Macro-F1": [cnn_macro_f1, eff_macro_f1]
})

results_df


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

# Assume these are already computed using evaluate_model()
# cnn_acc, cnn_macro_f1
# eff_acc, eff_macro_f1

models = ["CNN", "EfficientNet-B3"]

accuracy = [cnn_acc, eff_acc]
macro_f1 = [cnn_macro_f1, eff_macro_f1]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8,5))

plt.bar(x - width/2, accuracy, width, label="Accuracy")
plt.bar(x + width/2, macro_f1, width, label="Macro F1-score")

plt.xticks(x, models)
plt.ylabel("Score")
plt.ylim(0, 1)
plt.title("CNN vs EfficientNet-B3 Performance Comparison")
plt.legend()
plt.grid(axis="y")

plt.show()


# In[ ]:


# SAVE FINAL HIGH-ACCURACY MODEL
torch.save(effnet.state_dict(), "efficientnet_dr_weighted.pth")
print("Model saved successfully")


# In[ ]:




# In[ ]:




# In[ ]:


# =========================================================
# FINAL DR PREDICTION (PATH-BASED, JUPYTER-SAFE)
# =========================================================

# -------- Imports --------
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# -------- Device --------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- Load Trained Model --------
model = models.efficientnet_b3(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)

model.load_state_dict(torch.load("efficientnet_dr_weighted.pth", map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("Model loaded successfully")

# -------- Image Preprocessing --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------- DR Class Labels --------
DR_CLASSES = [
    "No Diabetic Retinopathy",
    "Mild Diabetic Retinopathy",
    "Moderate Diabetic Retinopathy",
    "Severe Diabetic Retinopathy",
    "Proliferative Diabetic Retinopathy"
]

# -------- Prediction Function --------
def predict_dr_from_path(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(img)
        prob = torch.softmax(out, dim=1)
        cls = torch.argmax(prob, dim=1).item()

    return DR_CLASSES[cls], prob[0][cls].item()

# -------- GIVE IMAGE PATH & RUN --------
# Paste the path of the image you uploaded in Jupyter
image_path = "0/47_left.jpeg"   # <-- CHANGE THIS

label, confidence = predict_dr_from_path(image_path)

print("Prediction:", label)
print("Confidence:", round(confidence * 100, 2), "%")


# In[ ]:





# In[ ]:




