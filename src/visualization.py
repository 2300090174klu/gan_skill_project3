import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from torchvision.utils import make_grid
import os

# Create directory first
os.makedirs("figures", exist_ok=True)

# =========================
# 1. LOSS CURVES
# =========================
def plot_loss_curves(g_losses, d_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(g_losses, label="Generator Loss", color='blue')
    plt.plot(d_losses, label="Discriminator Loss", color='red')
    plt.title("GAN Training Progress")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/loss_curves.png")
    print("Saved: figures/loss_curves.png")
    plt.close()

# =========================
# 2. LATENT SPACE INTERPOLATION
# =========================
def interpolate_latent_space(generator, latent_dim, device):
    generator.eval()
    # Pick two random points in latent space
    z1 = torch.randn(1, latent_dim, 1, 1).to(device)
    z2 = torch.randn(1, latent_dim, 1, 1).to(device)
    
    # Create 8 steps between z1 and z2
    steps = 8
    alpha = torch.linspace(0, 1, steps).to(device)
    
    # Linear interpolation: z_interp = (1-a)*z1 + a*z2
    interpolated_z = torch.cat([ (1 - a) * z1 + a * z2 for a in alpha])
    
    with torch.no_grad():
        samples = generator(interpolated_z)
    
    grid = make_grid(samples, nrow=steps, normalize=True)
    plt.figure(figsize=(12, 4))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.title("Disease Progression (Latent Interpolation)")
    plt.axis("off")
    plt.savefig("figures/interpolation_strip.png")
    print("Saved: figures/interpolation_strip.png")
    plt.close()

# =========================
# 3. t-SNE VISUALIZATION
# =========================
def plot_tsne(real_batch, fake_batch):
    # Flatten images to 1D: [Batch, Channels*H*W]
    real_flat = real_batch.view(real_batch.size(0), -1).cpu().numpy()
    fake_flat = fake_batch.view(fake_batch.size(0), -1).cpu().numpy()
    
    combined_data = np.concatenate([real_flat, fake_flat])
    labels = ["Real"] * len(real_flat) + ["Synthetic"] * len(fake_flat)
    
    # Reduce to 2D
    tsne = TSNE(n_components=2, perplexity=15, random_state=42)
    embeddings = tsne.fit_transform(combined_data)
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=embeddings[:, 0], y=embeddings[:, 1], hue=labels, palette="Set1")
    plt.title("t-SNE: Image Distribution Overlap")
    plt.savefig("figures/tsne_plot.png")
    print("Saved: figures/tsne_plot.png")
    plt.close()

# ==========================================
# MAIN EXECUTION (Replace with your actuals)
# ==========================================
if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    LATENT_DIM = 100 # Change this to your GAN's latent dim
    
    print("Starting visualization process...")

    # --- PART A: Plotting Losses ---
    # Replace these dummy lists with your actual saved loss lists
    dummy_g_loss = np.random.lognormal(0, 0.5, 100).tolist()
    dummy_d_loss = np.random.lognormal(0, 0.3, 100).tolist()
    plot_loss_curves(dummy_g_loss, dummy_d_loss)

    # --- PART B: Latent Interpolation ---
    # Replace 'MyGeneratorModel' with your actual Model Class and path
    # from model import Generator 
    # gen = Generator().to(DEVICE)
    # gen.load_state_dict(torch.load("generator.pth"))
    
    # DUMMY GENERATOR (For testing the script)
    class DummyGen(nn.Module):
        def forward(self, x): return torch.rand(x.size(0), 3, 64, 64)
    
    gen = DummyGen() 
    interpolate_latent_space(gen, LATENT_DIM, DEVICE)

    # --- PART C: t-SNE ---
    # Using random data as placeholders
    real_imgs = torch.rand(50, 3, 64, 64)
    fake_imgs = torch.rand(50, 3, 64, 64)
    plot_tsne(real_imgs, fake_imgs)

    print("\n✅ All visualizations generated in 'figures/' folder.")