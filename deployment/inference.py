import tensorflow as tf
import numpy as np
import cv2
import os
import zipfile

MODEL_PATH = "../checkpoints/G_final.keras"
LATENT_DIM = 100

generator = tf.keras.models.load_model(MODEL_PATH)

def generate_images(num_images=8, img_size=64, save_dir="outputs"):
    os.makedirs(save_dir, exist_ok=True)

    noise = tf.random.normal((num_images, LATENT_DIM))
    images = generator(noise, training=False)
    images = (images + 1) / 2.0  # [-1,1] → [0,1]

    saved_paths = []

    for i, img in enumerate(images):
        img = img.numpy()[:, :, 0]
        img = cv2.resize(img, (img_size, img_size))
        img = (img * 255).astype("uint8")

        path = os.path.join(save_dir, f"synthetic_{i}.png")
        cv2.imwrite(path, img)
        saved_paths.append(path)

    return saved_paths


def zip_images(image_paths, zip_name="synthetic_images.zip"):
    with zipfile.ZipFile(zip_name, "w") as zipf:
        for img in image_paths:
            zipf.write(img, arcname=os.path.basename(img))
    return zip_name
