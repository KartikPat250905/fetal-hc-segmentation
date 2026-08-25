"""
Standard U-Net for binary segmentation (fetal skull vs background).

Architecture: 4 downsampling blocks (encoder) -> bottleneck -> 4 upsampling
blocks (decoder) with skip connections from encoder to decoder at each
resolution. This is the classic Ronneberger et al. 2015 U-Net, sized down
slightly (32 base filters instead of 64) since HC18 is a fairly small
dataset (~700 training images after split) and a smaller model is less
prone to overfitting and trains faster.

Run directly to sanity-check the architecture:
    python src/unet_model.py
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, filters, name):
    """Two 3x3 convs + BN + ReLU. The basic repeated unit of the U-Net."""
    x = layers.Conv2D(filters, 3, padding="same", name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)
    x = layers.Conv2D(filters, 3, padding="same", name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_relu2")(x)
    return x


def build_unet(input_size=256, base_filters=32) -> Model:
    """Build a U-Net for (input_size, input_size, 1) grayscale ultrasound input.

    Returns a compiled-free Keras Model with a single sigmoid output channel
    (per-pixel probability of "skull"). Compile it yourself in train.py so
    the loss/optimizer choice stays visible and easy to change.
    """
    inputs = layers.Input(shape=(input_size, input_size, 1), name="ultrasound_image")

    # Encoder
    c1 = conv_block(inputs, base_filters, "enc1")
    p1 = layers.MaxPooling2D(2, name="pool1")(c1)

    c2 = conv_block(p1, base_filters * 2, "enc2")
    p2 = layers.MaxPooling2D(2, name="pool2")(c2)

    c3 = conv_block(p2, base_filters * 4, "enc3")
    p3 = layers.MaxPooling2D(2, name="pool3")(c3)

    c4 = conv_block(p3, base_filters * 8, "enc4")
    p4 = layers.MaxPooling2D(2, name="pool4")(c4)

    # Bottleneck
    bn = conv_block(p4, base_filters * 16, "bottleneck")

    # Decoder (each step: upsample, concat with matching encoder skip, conv_block)
    u4 = layers.Conv2DTranspose(base_filters * 8, 2, strides=2, padding="same", name="up4")(bn)
    u4 = layers.Concatenate(name="skip4")([u4, c4])
    d4 = conv_block(u4, base_filters * 8, "dec4")

    u3 = layers.Conv2DTranspose(base_filters * 4, 2, strides=2, padding="same", name="up3")(d4)
    u3 = layers.Concatenate(name="skip3")([u3, c3])
    d3 = conv_block(u3, base_filters * 4, "dec3")

    u2 = layers.Conv2DTranspose(base_filters * 2, 2, strides=2, padding="same", name="up2")(d3)
    u2 = layers.Concatenate(name="skip2")([u2, c2])
    d2 = conv_block(u2, base_filters * 2, "dec2")

    u1 = layers.Conv2DTranspose(base_filters, 2, strides=2, padding="same", name="up1")(d2)
    u1 = layers.Concatenate(name="skip1")([u1, c1])
    d1 = conv_block(u1, base_filters, "dec1")

    outputs = layers.Conv2D(1, 1, activation="sigmoid", name="mask_output")(d1)

    return Model(inputs, outputs, name="unet_fetal_hc")


def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """Dice similarity coefficient, used both as a metric and inside the loss."""
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    """BCE + Dice combined loss — BCE gives stable per-pixel gradients early in
    training, Dice directly optimizes the overlap metric we actually care
    about. Common combo for medical image segmentation with class imbalance
    (skull is a small fraction of the image)."""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)


if __name__ == "__main__":
    model = build_unet(input_size=256, base_filters=32)
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")

    # Sanity-check a forward pass with random input
    import numpy as np
    dummy = np.random.rand(2, 256, 256, 1).astype("float32")
    out = model(dummy)
    print(f"Forward pass OK. Input shape: {dummy.shape} -> output shape: {out.shape}")
    assert out.shape == (2, 256, 256, 1)
    print("Output is in [0,1] (sigmoid):", float(tf.reduce_min(out)), "to", float(tf.reduce_max(out)))
