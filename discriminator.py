import tensorflow as tf
from tensorflow.keras import layers, Sequential

def build_discriminator(image_size=64, channels=1):
    model = Sequential(name="Discriminator")

    model.add(layers.Conv2D(64, 3, strides=2, padding="same",
                            input_shape=(image_size, image_size, channels)))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(128, 3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation="sigmoid"))

    return model
