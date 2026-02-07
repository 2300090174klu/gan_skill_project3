import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, ConcatDataset
from data_loader import RiceLeafDataset
import os

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 3

REAL_DIR = r"D:\gan_skilling_project3\dataset\real\train"
SYNTH_DIR = r"D:\gan_skilling_project3\dataset\gan_generated"

CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]

# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# =========================
# TRAIN FUNCTION
# =========================
def train(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

# =========================
# MAIN
# =========================
def main():

    # =========================
    # BASELINE (REAL ONLY)
    # =========================
    real_dataset = RiceLeafDataset(
        root_dir=REAL_DIR,
        classes=CLASSES,
        transform=transform
    )

    train_loader_real = DataLoader(
        real_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model_real = models.resnet18(weights=None)
    model_real.fc = nn.Linear(model_real.fc.in_features, NUM_CLASSES)
    model_real.to(DEVICE)

    optimizer = optim.Adam(model_real.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        loss = train(model_real, train_loader_real, optimizer, criterion)
        print(f"[Baseline] Epoch {epoch+1} Loss: {loss:.4f}")

    torch.save(model_real.state_dict(), "classifier_real.pth")

    # =========================
    # AUGMENTED (REAL + SYNTHETIC)
    # =========================
    synthetic_dataset = RiceLeafDataset(
        root_dir=SYNTH_DIR,
        classes=CLASSES,
        transform=transform
    )

    combined_dataset = ConcatDataset([
        real_dataset,
        synthetic_dataset
    ])

    train_loader_aug = DataLoader(
        combined_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model_aug = models.resnet18(weights=None)
    model_aug.fc = nn.Linear(model_aug.fc.in_features, NUM_CLASSES)
    model_aug.to(DEVICE)

    optimizer = optim.Adam(model_aug.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        loss = train(model_aug, train_loader_aug, optimizer, criterion)
        print(f"[Augmented] Epoch {epoch+1} Loss: {loss:.4f}")

    torch.save(model_aug.state_dict(), "classifier_augmented.pth")

    print("✅ Module 4B – Classifier Training Completed Successfully")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()
