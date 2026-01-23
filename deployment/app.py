import streamlit as st
from inference import generate_images, zip_images
from PIL import Image

st.set_page_config(page_title="Chest X-ray GAN", layout="wide")

st.title("🫁 Synthetic Chest X-ray Generator (Vanilla GAN)")

num_images = st.slider("Number of images", 1, 20, 8)
img_size = st.selectbox("Image size", [64, 128, 256])

if st.button("Generate Images"):
    paths = generate_images(num_images, img_size)

    cols = st.columns(4)
    for i, path in enumerate(paths):
        img = Image.open(path)
        cols[i % 4].image(
            img,
            caption=f"Image {i+1}",
            use_container_width=True   # ✅ FIXED
        )

    zip_file = zip_images(paths)
    with open(zip_file, "rb") as f:
        st.download_button(
            label="📥 Download ZIP",
            data=f,
            file_name="synthetic_xrays.zip"
        )
