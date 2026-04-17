"""
Title:       data_utils.py
Author:      Sarper Sakmak
ID:          14008175400
Section:     2
Assignment:  CMPE 442 Programming Assignment-2
Description:
    - Downloads and loads the MNIST-784 dataset using scikit-learn (openml).
    - Selects a stratified subset of 10,000 samples using a fixed random seed
      derived from the student number: seed = 14008175400 % 200 = 0.
    - Splits the 10,000 samples into:
        * Training set   : 70%  (7,000 samples)
        * Validation set : 15%  (1,500 samples)
        * Test set       : 15%  (1,500 samples)
      using two sequential stratified train_test_split calls.
    - Flattens 28x28 images into 784-dimensional vectors (already flat in MNIST-784).
    - Normalizes pixel values to the range [0, 1] by dividing by 255.
"""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Fix random seed for reproducibility
STUDENT_ID = 14008175400
SEED       = STUDENT_ID % 200   # seed = 0
np.random.seed(SEED)


def load_mnist_subset():
    """
    STEP 1: Download the MNIST-784 dataset and extract a stratified subset
            of 10,000 samples using seed = student_number % 200 = 0.

    The full dataset contains 70,000 grayscale images of handwritten digits
    (0-9), each represented as a 784-dimensional vector (28x28 flattened).

    Returns
    -------
    X_subset : numpy array of shape (10000, 784) – raw pixel values [0, 255]
    y_subset : numpy array of shape (10000,)     – integer class labels [0, 9]
    """
    print("[data_utils] Fetching MNIST-784 from OpenML (may take a moment)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X, y  = mnist.data, mnist.target.astype(int)   # X: (70000, 784) | y: (70000,)
    print(f"[data_utils] Full dataset loaded -> X: {X.shape}, y: {y.shape}")

    # Stratified selection of 10,000 samples from the full 70,000
    X_subset, _, y_subset, _ = train_test_split(
        X, y,
        train_size=10_000,
        random_state=SEED,
        stratify=y
    )
    print(f"[data_utils] Stratified subset selected -> {X_subset.shape[0]} samples "
          f"(seed={SEED})")
    return X_subset, y_subset


def split_and_normalize(X_subset, y_subset):
    """
    STEP 2: Split the 10,000-sample subset into train / val / test sets and
            normalize pixel values to [0, 1].

    Split strategy:
        - First  split : 70% train  (7,000), 30% temp  (3,000)
        - Second split : 50% of temp -> val  (1,500 = 15% total)
                         50% of temp -> test (1,500 = 15% total)

    Normalization:
        - Divide all pixel values by 255 so every feature lies in [0, 1].

    Parameters
    ----------
    X_subset : numpy array of shape (10000, 784) – raw pixel values
    y_subset : numpy array of shape (10000,)     – integer labels

    Returns
    -------
    X_train, X_val, X_test : normalized numpy float32 arrays
    y_train, y_val, y_test : integer label arrays
    """
    # First split: separate training set from the temporary hold-out pool
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_subset, y_subset,
        test_size=0.30,
        random_state=SEED,
        stratify=y_subset
    )

    # Second split: divide the hold-out pool equally into validation and test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    print(f"[data_utils] Dataset split -> "
          f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Normalize pixel values to [0, 1]
    X_train = X_train.astype(np.float32) / 255.0
    X_val   = X_val.astype(np.float32)   / 255.0
    X_test  = X_test.astype(np.float32)  / 255.0

    print(f"[data_utils] Pixel values normalized to [0, 1] (divided by 255)")
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_mnist_data():
    """
    STEP 3: Full pipeline – load, subset, split, and normalize MNIST data.

    Convenience wrapper that calls load_mnist_subset() and split_and_normalize()
    in sequence and returns all six arrays ready for model training.

    Returns
    -------
    X_train : (7000, 784)  float32, normalized
    X_val   : (1500, 784)  float32, normalized
    X_test  : (1500, 784)  float32, normalized
    y_train : (7000,)      int
    y_val   : (1500,)      int
    y_test  : (1500,)      int
    """
    X_subset, y_subset = load_mnist_subset()
    X_train, X_val, X_test, y_train, y_val, y_test = split_and_normalize(
        X_subset, y_subset
    )
    return X_train, X_val, X_test, y_train, y_val, y_test