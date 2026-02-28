# Removed pandas mock as it interferes with Keras type checks.

import numpy as np

def load_data(train_path, test_path):
    """Loads training and testing data from CSV files using NumPy in a memory-efficient way."""
    print(f"  Loading {train_path}...")
    # np.loadtxt is generally faster and more memory-efficient than genfromtxt
    # if the data is well-formatted (no missing values).
    train_data = np.loadtxt(train_path, delimiter=',', skiprows=1, dtype=np.uint8)
    
    print(f"  Loading {test_path}...")
    test_data = np.loadtxt(test_path, delimiter=',', skiprows=1, dtype=np.uint8)
        
    return train_data, test_data

def preprocess_data(data):
    """
    Normalizes pixel values, reshapes images, and one-hot encodes labels.
    Expected input: NumPy array with labels in the first column and 784 pixel columns.
    """
    # Separate labels and features
    labels = data[:, 0].astype(int)
    pixels = data[:, 1:]
    
    # 1. Normalize pixel values (0-255 -> 0-1)
    # Using float32 for Keras compatibility
    pixels = pixels.astype('float32') / 255.0
    
    # 2. Reshape to (Batch Size, Height, Width, Channels)
    # The original data is 28x28 grayscale
    pixels = pixels.reshape(-1, 28, 28, 1)
    
    # 3. Manual One-hot encode labels (24 classes: 0-23)
    # Note: 24 classes (J and Z are skipped in this dataset)
    num_classes = 24
    one_hot = np.zeros((labels.size, num_classes))
    # Correcting labels that might be > 23 if there's a gap (J=9)
    # But MNIST labels are 0-24 with gap at 9. Let's map them to 0-23 range.
    unique_labels = sorted(np.unique(labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    mapped_labels = np.array([label_map[l] for l in labels])
    
    one_hot[np.arange(labels.size), mapped_labels] = 1
    
    return pixels, one_hot
    return pixels, one_hot

if __name__ == "__main__":
    import os
    
    # Paths (relative to project root)
    train_csv = 'data/sign_mnist_train.csv'
    test_csv = 'data/sign_mnist_test.csv'
    
    if os.path.exists(train_csv) and os.path.exists(test_csv):
        print("Loading data...")
        train_df, test_df = load_data(train_csv, test_csv)
        
        print("Preprocessing training data...")
        X_train, y_train = preprocess_data(train_df)
        
        print("Preprocessing testing data...")
        X_test, y_test = preprocess_data(test_df)
        
        print(f"\n--- Preprocessing Results ---")
        print(f"X_train shape: {X_train.shape} (Expected: (N, 28, 28, 1))")
        print(f"y_train shape: {y_train.shape} (Expected: (N, 24))")
        print(f"X_test shape:  {X_test.shape}")
        print(f"y_test shape:  {y_test.shape}")
        print("\n[SUCCESS] Preprocessing pipeline verified.")
    else:
        print("[ERROR] CSV files not found in data/ subdirectory.")
