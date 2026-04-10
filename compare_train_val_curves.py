# compare_train_val_curves.py

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_DIR = "models"
EPOCH_LIST = [10, 20, 50, 100]

# =========================
# TRAIN vs VALIDATION LOSS
# =========================
plt.figure()

for epoch in EPOCH_LIST:

    path = os.path.join(MODEL_DIR, f"metrics_val_{epoch}.json")

    if not os.path.exists(path):
        print(f"{path} not found, skipping...")
        continue

    with open(path, "r") as f:
        metrics = json.load(f)

    train_loss = metrics["train_loss"]
    val_loss = metrics["val_loss"]

    epochs_range = range(1, len(train_loss) + 1)

    # Plot only validation for comparison (cleaner graph)
    plt.plot(
        epochs_range,
        val_loss,
        marker='o',
        label=f"Val Loss ({epoch} epochs)"
    )

plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Validation Loss Comparison (10 vs 20 vs 50 vs 100)")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(MODEL_DIR, "val_loss_comparison.png"))
plt.close()


# =========================
# TRAIN vs VALIDATION ACCURACY
# =========================
plt.figure()

for epoch in EPOCH_LIST:

    path = os.path.join(MODEL_DIR, f"metrics_val_{epoch}.json")

    if not os.path.exists(path):
        print(f"{path} not found, skipping...")
        continue

    with open(path, "r") as f:
        metrics = json.load(f)

    val_acc = metrics["val_accuracy"]

    epochs_range = range(1, len(val_acc) + 1)

    plt.plot(
        epochs_range,
        val_acc,
        marker='o',
        label=f"Val Acc ({epoch} epochs)"
    )

plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Validation Accuracy Comparison (10 vs 20 vs 50 vs 100)")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(MODEL_DIR, "val_accuracy_comparison.png"))
plt.close()

print("✅ Validation comparison graphs saved!")