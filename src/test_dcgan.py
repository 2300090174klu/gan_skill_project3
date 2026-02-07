import torch
from dcgan_model import DCGAN

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Initialize DCGAN
dcgan = DCGAN(
    latent_dim=100,
    img_channels=3,
    device=device
)

# -----------------------------
# Test Generator
# -----------------------------
z = torch.randn(4, 100, 1, 1).to(device)  # batch of 4 noise vectors
fake_images = dcgan.generator(z)

print("Generator output shape:", fake_images.shape)

# -----------------------------
# Test Discriminator
# -----------------------------
d_output = dcgan.discriminator(fake_images)

print("Discriminator output shape:", d_output.shape)
print("Discriminator values:", d_output)
