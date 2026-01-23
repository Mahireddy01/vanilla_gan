import tensorflow as tf
import numpy as np
import yaml
from pathlib import Path

# -------------------------------------------------
# Load config
# -------------------------------------------------
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# -------------------------------------------------
# Create required directories
# -------------------------------------------------
def create_dirs():
    Path("data/processed").mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# Load chest X-ray images from ALL subfolders
# (Fibrosis / Normal / Pneumonia)
# -------------------------------------------------
def load_chest_xray_images(data_dir, image_size):
    images = []
    data_dir = Path(data_dir)

    for class_dir in data_dir.iterdir():
        if class_dir.is_dir():
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                    img = tf.keras.preprocessing.image.load_img(
                        img_path,
                        color_mode="grayscale",
                        target_size=(image_size, image_size)
                    )
                    img = tf.keras.preprocessing.image.img_to_array(img)
                    images.append(img)

    if len(images) == 0:
        raise ValueError("❌ No images found in dataset folders")

    images = np.array(images, dtype="float32")

    print(f"[INFO] Total chest X-ray images loaded: {len(images)}")

    # Normalize to [-1, 1] (required for TANH generator)
    images = (images / 127.5) - 1.0

    return images

# -------------------------------------------------
# Create TensorFlow Dataset for GAN
# -------------------------------------------------
def create_tf_dataset(images, batch_size):
    ds = tf.data.Dataset.from_tensor_slices(images)
    ds = ds.shuffle(buffer_size=1024)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

# -------------------------------------------------
# Main function (used by GAN training)
# -------------------------------------------------
def get_dataset():
    config = load_config()
    create_dirs()

    images = load_chest_xray_images(
        data_dir="data",
        image_size=config["dataset"]["image_size"]
    )

    # Save processed images (optional but good practice)
    np.save("data/processed/train_images.npy", images)

    train_ds = create_tf_dataset(
        images,
        config["training"]["batch_size"]
    )

    return train_ds

# -------------------------------------------------
# Test preprocessing
# -------------------------------------------------
if __name__ == "__main__":
    train_ds = get_dataset()
    print("✅ Preprocessing completed for GAN")
    print("Train batches:", len(list(train_ds)))
