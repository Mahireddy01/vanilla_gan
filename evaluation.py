import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE
from scipy.linalg import sqrtm
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model

# -------------------------------------------------
# Paths
# -------------------------------------------------
REAL_DATA_PATH = "data/processed/train_images.npy"
GEN_MODEL_PATH = "checkpoints/G_final.keras"
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

LATENT_DIM = 100
NUM_SAMPLES = 200

# -------------------------------------------------
# Load real & generated images
# -------------------------------------------------
real_images = np.load(REAL_DATA_PATH)
real_images = real_images[:NUM_SAMPLES]

generator = tf.keras.models.load_model(GEN_MODEL_PATH)

noise = tf.random.normal((NUM_SAMPLES, LATENT_DIM))
fake_images = generator(noise, training=False).numpy()

# Rescale to [0,1]
real_images = (real_images + 1) / 2.0
fake_images = (fake_images + 1) / 2.0

# -------------------------------------------------
# 1️⃣ Diversity Score
# -------------------------------------------------
def diversity_score(images):
    flat = images.reshape(len(images), -1)
    distances = np.mean(np.std(flat, axis=0))
    return distances

div_real = diversity_score(real_images)
div_fake = diversity_score(fake_images)

print(f"Diversity (Real): {div_real:.4f}")
print(f"Diversity (Fake): {div_fake:.4f}")

# -------------------------------------------------
# 2️⃣ FID-PROXY using VGG16
# -------------------------------------------------
vgg = VGG16(include_top=False, weights="imagenet", input_shape=(64, 64, 3))
feature_extractor = Model(vgg.input, vgg.output)

def extract_features(images):
    images = np.repeat(images, 3, axis=-1)  # grayscale → RGB
    images = tf.image.resize(images, (64, 64))
    features = feature_extractor.predict(images, verbose=0)
    return features.reshape(len(features), -1)

real_feat = extract_features(real_images)
fake_feat = extract_features(fake_images)

mu1, sigma1 = real_feat.mean(axis=0), np.cov(real_feat, rowvar=False)
mu2, sigma2 = fake_feat.mean(axis=0), np.cov(fake_feat, rowvar=False)

covmean = sqrtm(sigma1 @ sigma2)
fid_proxy = np.sum((mu1 - mu2)**2) + np.trace(sigma1 + sigma2 - 2 * covmean)

print(f"FID-Proxy Score: {fid_proxy:.2f}")

# -------------------------------------------------
# 3️⃣ Visualization – Real vs Fake Grid
# -------------------------------------------------
plt.figure(figsize=(6, 6))
for i in range(8):
    plt.subplot(4, 4, i + 1)
    plt.imshow(real_images[i, :, :, 0], cmap="gray")
    plt.axis("off")
for i in range(8):
    plt.subplot(4, 4, i + 9)
    plt.imshow(fake_images[i, :, :, 0], cmap="gray")
    plt.axis("off")
plt.suptitle("Top: Real | Bottom: Fake")
plt.savefig(FIG_DIR / "real_vs_fake_grid.png")
plt.close()

# -------------------------------------------------
# 4️⃣ Latent Space Interpolation
# -------------------------------------------------
z1 = tf.random.normal((1, LATENT_DIM))
z2 = tf.random.normal((1, LATENT_DIM))

alphas = np.linspace(0, 1, 8)
plt.figure(figsize=(8, 2))

for i, a in enumerate(alphas):
    z = (1 - a) * z1 + a * z2
    img = generator(z, training=False)[0]
    img = (img + 1) / 2.0
    plt.subplot(1, 8, i + 1)
    plt.imshow(img[:, :, 0], cmap="gray")
    plt.axis("off")

plt.savefig(FIG_DIR / "latent_interpolation.png")
plt.close()

# -------------------------------------------------
# 5️⃣ t-SNE Visualization
# -------------------------------------------------
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
combined = np.vstack([real_feat, fake_feat])
labels = np.array([0]*len(real_feat) + [1]*len(fake_feat))

embeddings = tsne.fit_transform(combined)

plt.figure(figsize=(6, 6))
plt.scatter(
    embeddings[labels == 0, 0],
    embeddings[labels == 0, 1],
    label="Real",
    alpha=0.6
)
plt.scatter(
    embeddings[labels == 1, 0],
    embeddings[labels == 1, 1],
    label="Fake",
    alpha=0.6
)
plt.legend()
plt.title("t-SNE: Real vs Synthetic Chest X-rays")
plt.savefig(FIG_DIR / "tsne_plot.png")
plt.close()

print("✅ Module-4 Evaluation Completed")
