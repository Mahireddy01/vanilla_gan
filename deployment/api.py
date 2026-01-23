from fastapi import FastAPI
from fastapi.responses import FileResponse
from inference import generate_images, zip_images

app = FastAPI(title="Chest X-ray GAN API")

@app.get("/")
def home():
    return {"message": "Synthetic Chest X-ray GAN API"}

@app.get("/generate")
def generate(num_images: int = 8, img_size: int = 64):
    paths = generate_images(num_images, img_size)
    zip_path = zip_images(paths)
    return FileResponse(zip_path, filename="synthetic_xrays.zip")
