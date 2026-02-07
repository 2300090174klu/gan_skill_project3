from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
import base64
from io import BytesIO
from torchvision.utils import save_image
import sys
import os

# Add src to path to import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dcgan_model import Generator

app = FastAPI(title="Rice Leaf GAN API")

# =========================
# CONFIG & MODEL LOADING
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_DIM = 100
MODEL_PATH = r"D:\gan_skilling_project3\checkpoints\G_epoch_050.pth"  # Using 50th epoch

print(f"Loading model from {MODEL_PATH}...")
generator = Generator(latent_dim=LATENT_DIM, img_channels=3).to(DEVICE)

if os.path.exists(MODEL_PATH):
    generator.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    generator.eval()
    print("✅ Model loaded successfully!")
else:
    print("⚠️ Model file not found. Using random weights (for testing only).")

# =========================
# DATA MODELS
# =========================
class GenerateRequest(BaseModel):
    disease: str
    count: int

# =========================
# ROUTES
# =========================
@app.get("/", response_class=HTMLResponse)
async def read_root():
    # Serve the index.html file directly
    with open(r"D:\gan_skilling_project3\templates\index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/generate")
async def generate(req: GenerateRequest):
    print(f"Generating {req.count} images for {req.disease}...")
    
    # Generate Noise
    noise = torch.randn(req.count, LATENT_DIM, 1, 1, device=DEVICE)
    
    # Generate Images
    with torch.no_grad():
        fake_imgs = generator(noise)
        # Normalize to [0, 1] from [-1, 1]
        fake_imgs = (fake_imgs + 1) / 2.0
        fake_imgs = fake_imgs.clamp(0, 1)

    # Convert to Base64
    img_list = []
    for i in range(fake_imgs.size(0)):
        # To PIL
        img = transforms.ToPILImage()(fake_imgs[i].cpu())
        
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        img_list.append(img_str)

    return {
        "disease": req.disease,
        "count": req.count,
        "images": img_list
    }

# Helper for transform
from torchvision import transforms

if __name__ == "__main__":
    import uvicorn
    print("\nStarting local server...")
    print("👉 Open your browser to: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)