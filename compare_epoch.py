# compare_training_curves.py

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPOCH_LIST = [10, 20, 50]

plt.figure()

for epoch in EPOCH_LIST:

    json_path = f"models/metrics_{epoch}.json"

    if not os.path.exists(json_path):
        print(f"{json_path} not found, skipping...")
        continue

    with open(json_path, "r") as f:
        metrics = json.load(f)

    train_accuracy = metrics["accuracy"]
    epochs_range = range(1, len(train_accuracy) + 1)

    plt.plot(
        epochs_range,
        train_accuracy,
        marker='o',
        label=f"{epoch} Epoch Run"
    )


plt.xlabel("Epoch")
plt.ylabel("Training Accuracy")
plt.title("Training Accuracy Comparison (10 vs 20 vs 50)")
plt.legend()
plt.grid(True)

os.makedirs("models", exist_ok=True)
plt.savefig("models/training_comparison_10_20_50.png")
plt.close()

print("✅ Combined training accuracy graph saved.")