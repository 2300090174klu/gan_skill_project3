import torch
from torchvision.utils import save_image
from data_loader import get_dataloader
from dcgan_model import DCGAN
import os
import random


def main():
    # =========================
    # Config
    # =========================
    DATA_DIR = r"D:\gan_skilling_project3\dataset\real\train"
    CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]

    IMG_SIZE = 64
    BATCH_SIZE = 64
    EPOCHS = 50
    LATENT_DIM = 100
    LABEL_FLIP_PROB = 0.05
    GRAD_CLIP = 1.0

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    SAMPLE_DIR = "../samples"
    CHECKPOINT_DIR = "../checkpoints"

    os.makedirs(SAMPLE_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # =========================
    # Data
    # =========================
    train_loader = get_dataloader(
        root_dir=DATA_DIR,
        classes=CLASSES,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # =========================
    # Model
    # =========================
    dcgan = DCGAN(latent_dim=LATENT_DIM, device=DEVICE)

    fixed_noise = torch.randn(16, LATENT_DIM, 1, 1, device=DEVICE)

    # =========================
    # Training Loop
    # =========================
    for epoch in range(EPOCHS):
        for real_imgs, _ in train_loader:
            real_imgs = real_imgs.to(DEVICE)
            batch_size = real_imgs.size(0)

            # ----------------------
            # Label Smoothing
            # ----------------------
            real_labels = torch.full((batch_size,), 0.9, device=DEVICE)
            fake_labels = torch.zeros(batch_size, device=DEVICE)

            # ----------------------
            # Label Flipping
            # ----------------------
            if random.random() < LABEL_FLIP_PROB:
                real_labels, fake_labels = fake_labels, real_labels

            # ----------------------
            # Input Noise (early epochs)
            # ----------------------
            if epoch < 10:
                real_imgs = real_imgs + 0.05 * torch.randn_like(real_imgs)

            # ======================
            # Train Discriminator
            # ======================
            dcgan.opt_D.zero_grad()

            out_real = dcgan.discriminator(real_imgs).view(-1)
            loss_real = dcgan.criterion(out_real, real_labels)

            noise = torch.randn(batch_size, LATENT_DIM, 1, 1, device=DEVICE)
            fake_imgs = dcgan.generator(noise)

            out_fake = dcgan.discriminator(fake_imgs.detach()).view(-1)
            loss_fake = dcgan.criterion(out_fake, fake_labels)

            loss_D = loss_real + loss_fake
            loss_D.backward()

            torch.nn.utils.clip_grad_norm_(dcgan.discriminator.parameters(), GRAD_CLIP)
            dcgan.opt_D.step()

            # ======================
            # Train Generator
            # ======================
            dcgan.opt_G.zero_grad()

            out = dcgan.discriminator(fake_imgs).view(-1)
            loss_G = dcgan.criterion(out, real_labels)

            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(dcgan.generator.parameters(), GRAD_CLIP)
            dcgan.opt_G.step()

        # ======================
        # Logging
        # ======================
        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"D Loss: {loss_D.item():.4f} "
            f"G Loss: {loss_G.item():.4f}"
        )

        # ======================
        # Save Samples
        # ======================
        with torch.no_grad():
            samples = dcgan.generator(fixed_noise)
            save_image(
                samples,
                f"{SAMPLE_DIR}/epoch_{epoch+1:03d}.png",
                normalize=True
            )

        # ======================
        # Save Checkpoints
        # ======================
        torch.save(
            dcgan.generator.state_dict(),
            f"{CHECKPOINT_DIR}/G_epoch_{epoch+1:03d}.pth"
        )
        torch.save(
            dcgan.discriminator.state_dict(),
            f"{CHECKPOINT_DIR}/D_epoch_{epoch+1:03d}.pth"
        )

    print("✅ DCGAN Training Completed")


if __name__ == "__main__":
    main()
