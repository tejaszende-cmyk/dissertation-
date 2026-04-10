# plot_metrics_100.py

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_DIR = "models"
EPOCH_USED = 100

# =========================
# Load metrics file
# =========================
path = os.path.join(MODEL_DIR, f"metrics_{EPOCH_USED}.json")

if not os.path.exists(path):
    raise FileNotFoundError(f"{path} not found!")

with open(path, "r") as f:
    metrics = json.load(f)

loss = metrics["loss"]
accuracy = metrics["accuracy"]

epochs = range(1, len(loss) + 1)

os.makedirs(MODEL_DIR, exist_ok=True)

# =========================
# Accuracy Plot
# =========================
plt.figure()
plt.plot(epochs, accuracy, marker='o')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Epoch vs Accuracy ({EPOCH_USED} epochs)")
plt.grid(True)

plt.savefig(os.path.join(MODEL_DIR, f"accuracy_{EPOCH_USED}.png"))
plt.close()

# =========================
# Loss Plot
# =========================
plt.figure()
plt.plot(epochs, loss, marker='o')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Epoch vs Loss ({EPOCH_USED} epochs)")
plt.grid(True)

plt.savefig(os.path.join(MODEL_DIR, f"loss_{EPOCH_USED}.png"))
plt.close()

print(f"✅ Graphs for {EPOCH_USED} epochs saved successfully!")