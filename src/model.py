
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Dropout,
    Flatten,
    Dense
)

def build_model():

    model = Sequential([
        # First convolution block
        Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same",
            input_shape=(48, 48, 1)
        ),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Second convolution block
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Third convolution block
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Classification layers
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(7, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()

    print("\nModel output shape:", model.output_shape)

    print("\nCNN model created successfully!")
