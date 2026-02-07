import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from data_loader import RiceLeafDataset
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 64
BATCH_SIZE = 32
NUM_CLASSES = 3
CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]

# PATH TO YOUR TEST DATA (Must be real images only)
TEST_DIR = r"D:\gan_skilling_project3\dataset\real_processed\test" 

# =========================
# PREPARATION
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

def load_model(path):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model_real.fc.in_features if 'model_real' in locals() else 512, NUM_CLASSES)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def get_predictions(model, loader):
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(filename)
    plt.close()

# =========================
# EVALUATION LOOP
# =========================
def main():
    # Load Test Data
    test_dataset = RiceLeafDataset(root_dir=TEST_DIR, classes=CLASSES, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model_paths = {
        "Baseline (Real Only)": "classifier_real.pth",
        "Augmented (Real + Synth)": "classifier_augmented.pth"
    }

    results = {}

    for name, path in model_paths.items():
        print(f"\n--- Evaluating {name} ---")
        model = load_model(path)
        y_true, y_pred = get_predictions(model, test_loader)
        
        # Calculate Metrics
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=CLASSES)
        results[name] = {"accuracy": acc, "report": report}
        
        print(f"Accuracy: {acc:.4f}")
        print(report)
        
        # Save Plot
        plot_filename = f"cm_{name.lower().replace(' ', '_')}.png"
        plot_confusion_matrix(y_true, y_pred, f"Confusion Matrix: {name}", plot_filename)
        print(f"Saved confusion matrix to {plot_filename}")

    # Summary Comparison
    print("\n" + "="*30)
    print("FINAL COMPARISON")
    print("="*30)
    for name, data in results.items():
        print(f"{name}: Accuracy = {data['accuracy']:.4f}")

if __name__ == "__main__":
    main()