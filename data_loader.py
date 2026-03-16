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
    Path("processed").mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# Load chest X-ray images (OPTIONAL class-wise)
# -------------------------------------------------
def load_chest_xray_images(data_dir, image_size):
    images = []
    data_dir = Path(data_dir)

    for img_path in data_dir.iterdir():
        if img_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            img = tf.keras.preprocessing.image.load_img(
                img_path,
                color_mode="grayscale",
                target_size=(image_size, image_size)
            )
            img = tf.keras.preprocessing.image.img_to_array(img)
            images.append(img)

    if len(images) == 0:
        raise ValueError(f"❌ No images found in {data_dir}")

    images = np.array(images, dtype="float32")

    print(f"[INFO] Loaded {len(images)} images from {data_dir}")

    # Normalize to [-1, 1] (for TANH generator)
    images = (images / 127.5) - 1.0

    return images

# -------------------------------------------------
# Create TensorFlow Dataset
# -------------------------------------------------
def create_tf_dataset(images, batch_size):
    ds = tf.data.Dataset.from_tensor_slices(images)
    ds = ds.shuffle(buffer_size=1024)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

# -------------------------------------------------
# MAIN FUNCTION FOR GAN TRAINING
# -------------------------------------------------
def get_dataset(class_name=None):
    config = load_config()
    create_dirs()

    if class_name is None:
        # Backward compatibility (OLD behavior)
        data_path = "data"
        raise ValueError(
            "❌ class_name must be provided (Fibrosis or Normal) for GAN training"
        )
    else:
        data_path = f"data/{class_name}"

    images = load_chest_xray_images(
        data_dir=data_path,
        image_size=config["dataset"]["image_size"]
    )

    # Save processed images (optional)
    np.save(f"processed/train_images_{class_name}.npy", images)

    train_ds = create_tf_dataset(
        images,
        config["training"]["batch_size"]
    )

    return train_ds

# -------------------------------------------------
# Test
# -------------------------------------------------
if __name__ == "__main__":
    ds = get_dataset("Normal")
    print("✅ GAN dataset ready (Fibrosis)")