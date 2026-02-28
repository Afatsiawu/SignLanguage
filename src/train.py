# Mocking pandas is removed as it causes TypeError in Keras/TensorFlow internal type checks.
# If pandas is needed, it should be installed properly.

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import sys
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_data, preprocess_data
from model import build_model

# ===========================
#   HYPERPARAMETERS
# ===========================
BATCH_SIZE    = 32
EPOCHS        = 10
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = 'models/asl_model.keras'

# ===========================
#   PATHS
# ===========================
TRAIN_CSV = 'data/sign_mnist_train.csv'
TEST_CSV  = 'data/sign_mnist_test.csv'

def plot_history(history, save_path='models/training_history.png'):
    """Plots and saves training accuracy & loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_ylabel('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history plot saved to '{save_path}'.")

def main():
    # 1. Load and preprocess data
    print("Loading data...")
    train_data, test_data = load_data(TRAIN_CSV, TEST_CSV)

    print("Preprocessing data...")
    X_train, y_train = preprocess_data(train_data)
    X_test,  y_test  = preprocess_data(test_data)
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test:  {X_test.shape},  y_test:  {y_test.shape}")

    # 2. Build model
    print("\nBuilding model...")
    model = build_model(input_shape=(28, 28, 1), num_classes=y_train.shape[1])
    model.summary()

    # 3. Compile
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 4. Callbacks
    os.makedirs('models', exist_ok=True)
    callbacks = [
        # Save the best model automatically
        ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        # Stop early if validation stops improving
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate when stuck
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # 5. Train
    print(f"\nStarting training for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # 6. Evaluate and Save
    print("\nFinal Evaluation on Test Set:")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Accuracy: {accuracy * 100:.2f}%")
    print(f"  Test Loss:     {loss:.4f}")

    plot_history(history)
    print(f"\nBest model saved to '{MODEL_SAVE_PATH}'.")
    print("\n[SUCCESS] Training Complete!")

if __name__ == "__main__":
    main()
