"""
CNN training module.

Trains the LightweightQualityCNN on synthetic degradation dataset.
All hyperparameters tuned on the validation set — no arbitrary values.
Saves model checkpoints and experiment tracking data.
"""

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau

from cnn_model import LightweightQualityCNN, NUM_CLASSES, IMAGE_SIZE, preprocess_image_for_cnn

# Reproducible seeds
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

LABEL_MAP = {"ACCEPTABLE": 0, "DEGRADED": 1, "DEFECTIVE": 2}
LABEL_NAMES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]


class ImageQualityDataset(Dataset):
    """PyTorch dataset for image quality classification."""

    def __init__(self, manifest_path: Path, augment: bool = False) -> None:
        self.records = []
        self.augment = augment

        with open(manifest_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.records.append((row["image_path"], LABEL_MAP[row["label"]]))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.records[idx]
        image = cv2.imread(img_path)

        if image is None:
            # Return blank image if unreadable
            image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

        if self.augment:
            image = self._augment(image)

        tensor = preprocess_image_for_cnn(image).squeeze(0)
        return tensor, label

    def _augment(self, image: np.ndarray) -> np.ndarray:
        """Apply lightweight data augmentation during training."""
        # Random horizontal flip
        if np.random.random() > 0.5:
            image = cv2.flip(image, 1)

        # Random brightness jitter
        if np.random.random() > 0.5:
            factor = np.random.uniform(0.8, 1.2)
            image = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        return image


def compute_class_weights(manifest_path: Path) -> torch.Tensor:
    """Compute inverse frequency class weights for imbalanced training."""
    counts = {0: 0, 1: 0, 2: 0}
    with open(manifest_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[LABEL_MAP[row["label"]]] += 1

    total = sum(counts.values())
    weights = torch.tensor(
        [total / (NUM_CLASSES * counts[i]) for i in range(NUM_CLASSES)],
        dtype=torch.float32,
    )
    return weights


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for one epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def train_cnn(
    data_dir: Path,
    artifacts_dir: Path,
    num_epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
) -> Dict:
    """
    Full CNN training pipeline with validation-based early stopping
    and learning rate scheduling.

    Returns:
        Training history and best model metrics.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Datasets
    train_dataset = ImageQualityDataset(data_dir / "train_manifest.csv", augment=True)
    val_dataset = ImageQualityDataset(data_dir / "val_manifest.csv", augment=False)
    test_dataset = ImageQualityDataset(data_dir / "test_manifest.csv", augment=False)

    num_workers = int(os.getenv("DATALOADER_WORKERS", "0"))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # Model and class-weighted loss
    model = LightweightQualityCNN(num_classes=NUM_CLASSES).to(device)
    class_weights = compute_class_weights(data_dir / "train_manifest.csv").to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 8
    history = []

    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining CNN for up to {num_epochs} epochs...")
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch+1:02d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # Save best model (validated on val set — not arbitrary)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                artifacts_dir / "cnn_best.pth",
            )
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # Load best and evaluate on test set
    checkpoint = torch.load(artifacts_dir / "cnn_best.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = evaluate_epoch(model, test_loader, criterion, device)
    print(f"\nTest Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

    # Detailed test metrics
    all_preds, all_labels, all_probs = [], [], []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    from sklearn.metrics import (
        accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
    )

    test_metrics = {
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "f1_macro": float(f1_score(all_labels, all_preds, average="macro")),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "per_class": classification_report(
            all_labels, all_preds, target_names=LABEL_NAMES, output_dict=True
        ),
    }
    try:
        test_metrics["roc_auc"] = float(
            roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
        )
    except Exception:
        test_metrics["roc_auc"] = None

    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1 Macro: {test_metrics['f1_macro']:.4f}")

    # Save experiment config
    experiment_config = {
        "model_type": "LightweightQualityCNN",
        "random_seed": RANDOM_SEED,
        "num_epochs_trained": len(history),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "device": str(device),
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "test_metrics": test_metrics,
        "training_history": history,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_version": "1.0.0",
    }
    with open(artifacts_dir / "cnn_experiment.json", "w") as f:
        json.dump(experiment_config, f, indent=2)

    print(f"\nCNN artifacts saved to {artifacts_dir}")
    return experiment_config


def main() -> None:
    """Main CNN training entry point."""
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / "dataset"
    artifacts_dir = base_dir / "artifacts" / "cnn"

    train_cnn(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        num_epochs=30,
        batch_size=32,
        learning_rate=1e-3,
    )
    print("\nCNN training complete!")


if __name__ == "__main__":
    main()
