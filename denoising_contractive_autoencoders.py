"""
Denoising and Contractive Autoencoders
Robust image reconstruction and noise-resistant feature learning on MNIST.

- Denoising Autoencoder (DAE): trained to reconstruct a clean image
  from a noise-corrupted input.
- Contractive Autoencoder (CAE): adds a Jacobian penalty so the latent
  representation changes little when the input changes slightly.

Usage:
    python denoising_contractive_autoencoders.py
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

LATENT_DIM = 32
NOISE_FACTOR = 0.3
CAE_LAMBDA = 1e-4
EPOCHS = 20
BATCH_SIZE = 128


def load_data():
    (x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)
    return x_train, x_test


def add_noise(x, factor=NOISE_FACTOR):
    noisy = x + factor * np.random.normal(size=x.shape)
    return np.clip(noisy, 0.0, 1.0)


def build_autoencoder():
    inputs = layers.Input(shape=(784,))
    encoded = layers.Dense(256, activation="relu")(inputs)
    latent = layers.Dense(LATENT_DIM, activation="relu", name="latent")(encoded)
    decoded = layers.Dense(256, activation="relu")(latent)
    outputs = layers.Dense(784, activation="sigmoid")(decoded)
    autoencoder = models.Model(inputs, outputs, name="autoencoder")
    encoder = models.Model(inputs, latent, name="encoder")
    return autoencoder, encoder


def jacobian_penalty(encoder, x):
    """Squared Frobenius norm of the encoder Jacobian (contractive penalty)."""
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        tape.watch(x)
        latent = encoder(x)
    jacobian = tape.batch_jacobian(latent, x)          # (batch, latent, input)
    return tf.reduce_mean(tf.reduce_sum(tf.square(jacobian), axis=[1, 2]))


def psnr(clean, reconstructed):
    mse = np.mean((clean - reconstructed) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def train_denoising_autoencoder(x_train, x_test):
    model, _ = build_autoencoder()
    model.compile(optimizer="adam", loss="mse")
    x_train_noisy = add_noise(x_train)
    x_test_noisy = add_noise(x_test)
    model.fit(x_train_noisy, x_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
              validation_data=(x_test_noisy, x_test), verbose=2)
    reconstructed = model.predict(x_test_noisy)
    print(f"DAE  Test MSE : {np.mean((x_test - reconstructed) ** 2):.6f}")
    print(f"DAE  Test PSNR: {psnr(x_test, reconstructed):.2f} dB")
    return model


def train_contractive_autoencoder(x_train, x_test):
    model, encoder = build_autoencoder()
    optimizer = tf.keras.optimizers.Adam(0.001)
    dataset = tf.data.Dataset.from_tensor_slices(x_train).shuffle(10000).batch(BATCH_SIZE)

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for batch in dataset:
            with tf.GradientTape() as tape:
                reconstructed = model(batch, training=True)
                recon_loss = tf.reduce_mean(tf.square(batch - reconstructed))
                penalty = jacobian_penalty(encoder, batch)
                loss = recon_loss + CAE_LAMBDA * penalty
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            epoch_loss += float(loss)
        print(f"CAE  Epoch {epoch + 1}/{EPOCHS}  loss = {epoch_loss:.4f}")

    x_test_noisy = add_noise(x_test)
    reconstructed = model.predict(x_test_noisy)
    print(f"CAE  Test MSE : {np.mean((x_test - reconstructed) ** 2):.6f}")
    print(f"CAE  Test PSNR: {psnr(x_test, reconstructed):.2f} dB")
    return model


if __name__ == "__main__":
    tf.random.set_seed(42)
    np.random.seed(42)
    x_train, x_test = load_data()
    print("Training Denoising Autoencoder...")
    train_denoising_autoencoder(x_train, x_test)
    print("\nTraining Contractive Autoencoder...")
    train_contractive_autoencoder(x_train, x_test)
