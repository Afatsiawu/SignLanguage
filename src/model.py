from tensorflow import keras
from tensorflow.keras import layers

def build_model(input_shape=(28, 28, 1), num_classes=24):
    """
    Builds a CNN model for ASL hand gesture classification.

    Architecture:
    - 3 Convolutional blocks (Conv2D -> BatchNorm -> MaxPooling -> Dropout)
    - Flatten -> Dense -> Dropout -> Output
    """
    model = keras.Sequential([
        # Input
        layers.Input(shape=input_shape),

        # --- Block 1 ---
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # --- Block 2 ---
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # --- Block 3 ---
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.25),

        # --- Classifier ---
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        # Output: 24 classes (A-Z minus J and Z)
        layers.Dense(num_classes, activation='softmax')
    ], name='ASL_CNN')

    return model

if __name__ == "__main__":
    model = build_model()
    model.summary()
