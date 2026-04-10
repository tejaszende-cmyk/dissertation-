# src/train_with_validation.py

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import *
from src.dataset import get_dataloaders
from src.model import HybridModel


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(model, train_loader, val_loader, epochs, device):

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    train_loss_list = []
    train_acc_list = []

    val_loss_list = []
    val_acc_list = []

    for epoch in range(epochs):

        # =====================
        # TRAINING
        # =====================
        model.train()

        running_loss = 0
        correct = 0
        total = 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")

        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total

        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)

        # =====================
        # VALIDATION
        # =====================
        model.eval()

        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total

        val_loss_list.append(val_loss)
        val_acc_list.append(val_acc)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

    return train_loss_list, train_acc_list, val_loss_list, val_acc_list


def main():

    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, test_loader = get_dataloaders(
        csv_path=DATA_CSV,
        image_dir=IMAGE_DIR,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE
    )

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    for epochs in EPOCH_LIST:

        print(f"\n🔥 Training WITH VALIDATION for {epochs} epochs")

        model = HybridModel(NUM_CLASSES).to(device)

        train_loss, train_acc, val_loss, val_acc = train_model(
            model,
            train_loader,
            val_loader,
            epochs,
            device
        )

        model_path = f"{MODEL_SAVE_DIR}/hybrid_val_{epochs}.pth"
        torch.save(model.state_dict(), model_path)

        print(f"✅ Model saved at {model_path}")

        metrics = {
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        }

        metrics_path = f"{MODEL_SAVE_DIR}/metrics_val_{epochs}.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)

        print(f"📊 Metrics saved at {metrics_path}")


if __name__ == "__main__":
    main()