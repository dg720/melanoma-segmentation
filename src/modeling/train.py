"""Training script for the melanoma lesion segmentation model."""

from typing import Sequence

import numpy as np
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Input,
    MaxPool2D,
    UpSampling2D,
)
from tensorflow.keras.models import Model


def conv_block(x: tf.Tensor, num_filters: int) -> tf.Tensor:
    """Apply a pair of convolutional layers with batch normalisation.

    Args:
        x (tf.Tensor): Incoming feature map tensor.
        num_filters (int): Number of filters to use in each convolutional layer.

    Returns:
        tf.Tensor: Feature map refined by two convolutional layers and ReLU
        activations.
    """

    x = Conv2D(num_filters, (3, 3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(num_filters, (3, 3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    # Each convolutional block stacks two convolutions to increase capacity.
    return x


def build_model(shape: Sequence[int]) -> Model:
    """Construct a U-Net style convolutional neural network.

    Args:
        shape (Sequence[int]): Spatial dimensions and channel count of the
            input tensors, typically ``(height, width, channels)``.

    Returns:
        tensorflow.keras.Model: U-Net architecture ready for training.
    """

    num_filters = [64, 128, 256, 512]  # no. neurons in each of 4 building blocks
    inputs = Input((shape))  # shape of data

    skip_x = []
    x = inputs

    # Encoder - progressively increase feature depth while down-sampling spatial resolution.
    for f in num_filters:
        x = conv_block(x, f)
        skip_x.append(x)  # Retain activations for skip connections in decoder.
        x = MaxPool2D((2, 2))(x)
        # Down-sample the feature maps using max pooling to capture context.

    # Bridge (bottleneck layer)

    x = conv_block(x, 1024)
    # Another conv block with 1024 filters captures high-level semantics.

    num_filters.reverse()
    skip_x.reverse()
    # Reverse so that decoder iterates from the deepest encoder features.

    # Decoder
    for i, f in enumerate(num_filters):
        x = UpSampling2D((2, 2))(x)  # Upsample to recover spatial detail.
        xs = skip_x[i]
        x = Concatenate()([x, xs])  # Merge encoder features with decoder activations.
        x = conv_block(x, f)

    # output layer
    x = Conv2D(1, (1, 1), padding="same")(x)
    x = Activation("sigmoid")(x)  # Sigmoid suited for binary segmentation masks.

    return Model(inputs, x)


# load the saved Numpy arrayes (train and test data)

print("Load the Train and Test Data :")
allImagesNP = np.load("C:/Data-Sets/temp/Unet-Train-Melanoa-Images.npy")
maskImagesNP = np.load("C:/Data-Sets/temp/Unet-Train-Melanoa-Masks.npy")
allTestImagesNP = np.load("C:/Data-Sets/temp/Unet-Test-Melanoa-Images.npy")
maskTestImagesNP = np.load("C:/Data-Sets/temp/Unet-Test-Melanoa-Masks.npy")


print(allImagesNP.shape)
print(maskImagesNP.shape)
print(allTestImagesNP.shape)
print(maskTestImagesNP.shape)

Height = 128
Width = 128

# build the model

# import tensorflow as tf
# from model import build_model

shape = (128, 128, 3)

lr = 1e-4  # 0.001
batch_size = 8
epochs = 20

model = build_model(shape)
print(model.summary())

opt = tf.keras.optimizers.Adam(lr)
model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"])

stepsPerEpoch = int(np.ceil(len(allImagesNP) / batch_size))  # round up the result
validationSteps = int(np.ceil(len(allTestImagesNP) / batch_size))  # round up the result

best_model_file = "C:/Data-Sets/temp/melanoma-Unet.keras"

# special functions in keras that can be called during training
# allows monitoring / optimizing of training process (chainging vlaues during chaining)
# Reduce LR allows to reduce learning rate on plateau
# Earlystopping callback stops after 20 epochs if no improvement to avoid overfitting
callbacks = [
    ModelCheckpoint(best_model_file, verbose=1, save_best_only=True),
    ReduceLROnPlateau(
        monitor="val_loss", patience=5, factor=0.1, verbose=1, min_lr=1e-7
    ),
    EarlyStopping(monitor="val_accuracy", patience=10, verbose=1),
]

history = model.fit(
    allImagesNP,
    maskImagesNP,
    batch_size=batch_size,
    epochs=epochs,
    verbose=1,
    validation_data=(allTestImagesNP, maskTestImagesNP),
    steps_per_epoch=stepsPerEpoch,
    validation_steps=validationSteps,
    shuffle=True,
    callbacks=callbacks,
)
