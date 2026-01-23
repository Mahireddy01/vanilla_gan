import tensorflow as tf
from tensorflow.keras import Model
from generator import build_generator
from discriminator import build_discriminator

class VanillaGAN(Model):
    def __init__(self, latent_dim, image_size):
        super().__init__()
        self.latent_dim = latent_dim
        self.generator = build_generator(latent_dim, image_size)
        self.discriminator = build_discriminator(image_size)

    def compile(self, g_optimizer, d_optimizer, loss_fn):
        super().compile()
        self.g_optimizer = g_optimizer
        self.d_optimizer = d_optimizer
        self.loss_fn = loss_fn

    def train_step(self, real_images):
        batch_size = tf.shape(real_images)[0]

        # ---------------------
        # Train Discriminator
        # ---------------------
        noise = tf.random.normal((batch_size, self.latent_dim))
        fake_images = self.generator(noise, training=True)

        real_labels = tf.ones((batch_size, 1))
        fake_labels = tf.zeros((batch_size, 1))

        with tf.GradientTape() as tape:
            real_preds = self.discriminator(real_images, training=True)
            fake_preds = self.discriminator(fake_images, training=True)
            d_loss = (
                self.loss_fn(real_labels, real_preds) +
                self.loss_fn(fake_labels, fake_preds)
            )

        grads = tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.d_optimizer.apply_gradients(
            zip(grads, self.discriminator.trainable_variables)
        )

        # ---------------------
        # Train Generator
        # ---------------------
        misleading_labels = tf.ones((batch_size, 1))

        with tf.GradientTape() as tape:
            fake_images = self.generator(noise, training=True)
            preds = self.discriminator(fake_images, training=True)
            g_loss = self.loss_fn(misleading_labels, preds)

        grads = tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(
            zip(grads, self.generator.trainable_variables)
        )

        return {"d_loss": d_loss, "g_loss": g_loss}
