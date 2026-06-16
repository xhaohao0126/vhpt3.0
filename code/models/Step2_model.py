"""U-Net autoencoder matching Step2_models/model_140224 architecture."""

from tensorflow.keras import layers, models


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x


def build_unet(input_shape=(200, 100, 1)):
    inputs = layers.Input(shape=input_shape)

    c1 = conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2, padding="same")(c1)

    c2 = conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2, padding="same")(c2)

    c3 = conv_block(p2, 256)

    u1 = layers.UpSampling2D(2)(c3)
    u1 = layers.concatenate([u1, c2])
    c4 = conv_block(u1, 128)

    u2 = layers.UpSampling2D(2)(c4)
    u2 = layers.concatenate([u2, c1])
    c5 = conv_block(u2, 64)

    outputs = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(c5)

    return models.Model(inputs, outputs, name="vhpt_deblur_unet")
