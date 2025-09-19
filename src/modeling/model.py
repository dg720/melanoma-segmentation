"""Model architecture definitions for melanoma lesion segmentation."""

from typing import Sequence

import tensorflow as tf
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
        tensorflow.keras.Model: U-Net architecture ready for training or
        inference.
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
