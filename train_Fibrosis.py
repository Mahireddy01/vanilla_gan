import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv
import yaml
import datetime

from data_loader import get_dataset
from vanilla_gan import VanillaGAN

# -------------------------------------------------
# Load config
# -------------------------------------------------
with open("config.yaml") as f:
    config = yaml.safe_load(f)

LATENT_DIM = 100
EPOCHS = 120
BATCH_SIZE = 64
IMAGE_SIZE = config["dataset"]["image_size"]
SAVE_INTERVAL = 1

# -------------------------------------------------
# Create directories
# -------------------------------------------------
Path("training_visualizations/fibrosis").mkdir(parents=True, exist_ok=True)
Path("generated/fibrosis").mkdir(parents=True, exist_ok=True)
Path("checkpoints").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

# -------------------------------------------------
# TensorBoard
# -------------------------------------------------
log_dir = "logs/tensorboard/fibrosis_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
summary_writer = tf.summary.create_file_writer(log_dir)

# -------------------------------------------------
# Save grid images for training visualization
# -------------------------------------------------
def save_images(generator, epoch):

    noise = tf.random.normal((16, LATENT_DIM))
    images = generator(noise, training=False)

    images = (images + 1) / 2.0

    plt.figure(figsize=(4,4))

    for i in range(16):
        plt.subplot(4,4,i+1)
        plt.imshow(images[i,:,:,0], cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(f"training_visualizations/fibrosis/epoch_{epoch:03d}.png")
    plt.close()

# -------------------------------------------------
# Save individual fake images for dataset
# -------------------------------------------------
def generate_fake_dataset(generator, num_images=500):

    print("Generating fake Fibrosis X-ray dataset...")

    for i in range(num_images):

        noise = tf.random.normal((1, LATENT_DIM))
        fake_img = generator(noise, training=False)[0]

        fake_img = (fake_img + 1) / 2.0
        fake_img = (fake_img * 255).numpy().astype("uint8")

        plt.imsave(
            f"generated/fibrosis/fake_{i}.png",
            fake_img[:,:,0],
            cmap="gray"
        )

    print(f"✅ {num_images} fake images saved in generated/fibrosis")

# -------------------------------------------------
# Initialize GAN (Fibrosis dataset)
# -------------------------------------------------
train_ds = get_dataset("Fibrosis")

gan = VanillaGAN(LATENT_DIM, IMAGE_SIZE)

gan.compile(
    g_optimizer=tf.keras.optimizers.Adam(0.0002, beta_1=0.5, clipvalue=1.0),
    d_optimizer=tf.keras.optimizers.Adam(0.0002, beta_1=0.5, clipvalue=1.0),
    loss_fn=tf.keras.losses.BinaryCrossentropy()
)

# -------------------------------------------------
# CSV Logger
# -------------------------------------------------
csv_file = open("logs/training_log_fibrosis.csv","w",newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Epoch","Generator Loss","Discriminator Loss"])

# -------------------------------------------------
# Training Loop
# -------------------------------------------------
for epoch in range(1,EPOCHS+1):

    print(f"\n[FIBROSIS GAN] Epoch {epoch}/{EPOCHS}")

    g_losses=[]
    d_losses=[]

    for real_images in train_ds:

        losses = gan.train_step(real_images)

        g_losses.append(losses["g_loss"].numpy())
        d_losses.append(losses["d_loss"].numpy())

    g_loss=np.mean(g_losses)
    d_loss=np.mean(d_losses)

    csv_writer.writerow([epoch,g_loss,d_loss])
    csv_file.flush()

    with summary_writer.as_default():

        tf.summary.scalar("Generator Loss",g_loss,step=epoch)
        tf.summary.scalar("Discriminator Loss",d_loss,step=epoch)

    print(f"G Loss: {g_loss:.4f} | D Loss: {d_loss:.4f}")

    if epoch % SAVE_INTERVAL == 0:
        save_images(gan.generator,epoch)

    gan.generator.save(f"checkpoints/G_fibrosis_epoch_{epoch}.keras")

# -------------------------------------------------
# Save final models
# -------------------------------------------------
gan.generator.save("checkpoints/G_fibrosis.keras")
gan.discriminator.save("checkpoints/D_fibrosis.keras")

csv_file.close()

print("✅ Fibrosis GAN Training Completed")

# -------------------------------------------------
# Generate fake dataset images
# -------------------------------------------------
generate_fake_dataset(gan.generator, num_images=500)