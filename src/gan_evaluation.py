import torch
import numpy as np
import os
from torchvision.utils import save_image
from torchvision.models import resnet18, ResNet18_Weights
from scipy.linalg import sqrtm
from sklearn.metrics.pairwise import cosine_similarity

from dcgan_model import DCGAN
from data_loader import get_dataloader


# =========================
# Configuration
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 64
IMG_CHANNELS = 3
LATENT_DIM = 100
NUM_SAMPLES = 500

REAL_DIR = r"D:\gan_skilling_project3\dataset\real\train"
CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]

CHECKPOINT_DIR = "../checkpoints"
EVAL_DIR = "../evaluation"

os.makedirs(EVAL_DIR, exist_ok=True)


# =========================
# Feature Extractor (ResNet18)
# =========================
resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
resnet.fc = torch.nn.Identity()
resnet = resnet.to(DEVICE)
resnet.eval()


def extract_features(images):
    with torch.no_grad():
        feats = resnet(images.to(DEVICE))
    return feats.cpu().numpy()


# =========================
# FID Calculation
# =========================
def fid_score(real_feats, fake_feats):
    mu1, sigma1 = real_feats.mean(axis=0), np.cov(real_feats, rowvar=False)
    mu2, sigma2 = fake_feats.mean(axis=0), np.cov(fake_feats, rowvar=False)

    diff = mu1 - mu2
    covmean = sqrtm(sigma1 @ sigma2)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    return diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)


# =========================
# Nearest Neighbor (Memorization Check)
# =========================
def nearest_neighbor(fake_feats, real_feats):
    similarity = cosine_similarity(fake_feats, real_feats)
    return np.argmax(similarity, axis=1)


# =========================
# Main Evaluation
# =========================
def main():
    # Load Generator
    dcgan = DCGAN(
        latent_dim=LATENT_DIM,
        img_channels=IMG_CHANNELS,
        device=DEVICE
    )

    dcgan.generator.load_state_dict(
        torch.load(f"{CHECKPOINT_DIR}/G_epoch_050.pth", map_location=DEVICE)
    )
    dcgan.generator.eval()

    # Generate Fake Images
    noise = torch.randn(NUM_SAMPLES, LATENT_DIM, 1, 1, device=DEVICE)
    fake_imgs = dcgan.generator(noise)

    # Load Real Images (✅ FIX: classes added)
    loader = get_dataloader(
        root_dir=REAL_DIR,
        classes=CLASSES,
        img_size=IMG_SIZE,
        batch_size=NUM_SAMPLES,
        shuffle=True
    )
    real_imgs, _ = next(iter(loader))
    real_imgs = real_imgs.to(DEVICE)

    # Feature Extraction
    real_feats = extract_features(real_imgs)
    fake_feats = extract_features(fake_imgs)

    # Compute FID
    fid = fid_score(real_feats, fake_feats)
    print(f"✅ FID Score: {fid:.4f}")

    # Memorization Check
    nn_indices = nearest_neighbor(fake_feats, real_feats)

    # Save Generated vs Nearest Real Grid
    comparison = torch.cat([
        fake_imgs[:8],
        real_imgs[nn_indices[:8]]
    ])

    save_image(
        comparison,
        f"{EVAL_DIR}/generated_vs_nearest_real.png",
        normalize=True
    )

    print("✅ Module 4A GAN Evaluation Completed Successfully")


if __name__ == "__main__":
    main()
