import streamlit as st
import torch
import numpy as np
import zipfile
import io
from PIL import Image
from torchvision.utils import save_image

# Assuming your Generator class is in a file named model.py
# from model import Generator 

st.set_page_config(page_title="Rice Leaf GAN Generator", layout="wide")

st.title("🌾 Rice Leaf Disease Image Generator")
st.sidebar.header("Settings")

# Inputs
crop = st.sidebar.selectbox("Crop Type", ["Rice"])
disease_type = st.sidebar.selectbox("Disease Type", ["Bacterial leaf blight", "Brown spot", "Leaf smut"])
num_images = st.sidebar.slider("Number of images to generate", 1, 16, 4)

if st.sidebar.button("✨ Generate Images"):
    st.write(f"### Generating {num_images} images for {disease_type}...")
    
    # Placeholder for actual generation logic
    # latent_dim = 100
    # noise = torch.randn(num_images, latent_dim, 1, 1)
    # with torch.no_grad():
    #     fake_imgs = gen(noise) # Normalize if needed
    
    # DUMMY IMAGES for UI testing
    cols = st.columns(4)
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
        for i in range(num_images):
            # Create a random dummy image (Replace with model output)
            img_array = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            # Display in grid
            cols[i % 4].image(img, caption=f"Generated {i+1}", use_container_width=True)
            
            # Add to ZIP
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='PNG')
            zip_file.writestr(f"leaf_{disease_type}_{i}.png", img_byte_arr.getvalue())

    st.sidebar.download_button(
        label="📂 Download as ZIP",
        data=zip_buffer.getvalue(),
        file_name=f"{disease_type}_generated.zip",
        mime="application/zip"
    )

st.info("Note: Connect your 'generator.pth' in the script to see real AI outputs.")