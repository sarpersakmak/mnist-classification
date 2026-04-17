"""
Title:       mlp_model.py
Author:      Sarper Sakmak
ID:          14008175400
Section:     2
Assignment:  CMPE 442 Programming Assignment-2
Description:
    - Implements two Multilayer Perceptron (MLP) models using PyTorch's
      high-level nn.Sequential and nn.Linear modules.
    - Model A uses the ReLU activation function.
    - Model B uses the Tanh activation function.
    - Both models share the same architecture:
        * Input layer  : 784 neurons (flattened MNIST pixel values)
        * Hidden layer 1: 256 neurons + activation
        * Hidden layer 2: 128 neurons + activation
        * Output layer : 10 neurons  (one per digit class)
    - Training uses CrossEntropyLoss and the Adam optimizer.
    - Training and validation loss/accuracy are recorded per epoch for
      loss curve plotting and convergence analysis.
    - Provides a function to save loss curve PNG files into a report/ folder.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving PNGs
import matplotlib.pyplot as plt

# Fix random seeds for reproducibility
SEED = 14008175400 % 200   # seed = 0
np.random.seed(SEED)
torch.manual_seed(SEED)

# Training hyperparameters
LEARNING_RATE = 1e-3
BATCH_SIZE    = 64
NUM_EPOCHS    = 30
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_relu_model():
    """
    STEP 1: Build an MLP with ReLU activation functions using nn.Sequential.

    Architecture:
        Linear(784 -> 256) -> ReLU
        Linear(256 -> 128) -> ReLU
        Linear(128 ->  10)   [logits; softmax applied implicitly by CrossEntropyLoss]

    ReLU advantages  : fast convergence, avoids vanishing gradients for positive inputs.
    ReLU disadvantage: "dying ReLU" problem for large negative weights.

    Returns
    -------
    model : nn.Sequential – untrained MLP with ReLU activations
    """
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    )
    print(f"[mlp_model] ReLU model built -> "
          f"{sum(p.numel() for p in model.parameters()):,} trainable parameters")
    return model


def build_tanh_model():
    """
    STEP 2: Build an MLP with Tanh activation functions using nn.Sequential.

    Architecture:
        Linear(784 -> 256) -> Tanh
        Linear(256 -> 128) -> Tanh
        Linear(128 ->  10)   [logits; softmax applied implicitly by CrossEntropyLoss]

    Tanh advantages  : zero-centered outputs, smoother gradients.
    Tanh disadvantage: can saturate and slow down learning (vanishing gradients)
                       for very large/small inputs.

    Returns
    -------
    model : nn.Sequential – untrained MLP with Tanh activations
    """
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.Tanh(),
        nn.Linear(256, 128),
        nn.Tanh(),
        nn.Linear(128, 10)
    )
    print(f"[mlp_model] Tanh model built -> "
          f"{sum(p.numel() for p in model.parameters()):,} trainable parameters")
    return model


def make_data_loaders(X_train, y_train, X_val, y_val):
    """
    STEP 3: Convert numpy arrays to PyTorch TensorDatasets and wrap them
            in DataLoaders for mini-batch training.

    Parameters
    ----------
    X_train, y_train : training features and labels (numpy arrays)
    X_val, y_val     : validation features and labels (numpy arrays)

    Returns
    -------
    train_loader : DataLoader – shuffled mini-batches for training
    val_loader   : DataLoader – sequential batches for evaluation
    """
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    val_dataset   = TensorDataset(X_val_t,   y_val_t)

    train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

    print(f"[mlp_model] DataLoaders ready -> "
          f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    return train_loader, val_loader


def train_mlp(model, train_loader, val_loader, activation_name):
    """
    STEP 4: Train the given MLP model for NUM_EPOCHS epochs using
            CrossEntropyLoss and the Adam optimizer.

    At each epoch, training loss/accuracy and validation loss/accuracy
    are computed and stored for later plotting and analysis.

    Parameters
    ----------
    model           : nn.Sequential – the MLP to train
    train_loader    : DataLoader    – training mini-batches
    val_loader      : DataLoader    – validation mini-batches
    activation_name : str           – label for console output ('ReLU' or 'Tanh')

    Returns
    -------
    history : dict with keys 'train_loss', 'val_loss',
              'train_acc', 'val_acc' – lists of per-epoch values
    """
    model     = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  []
    }

    print(f"\n[mlp_model] ─── Training MLP ({activation_name}) for {NUM_EPOCHS} epochs "
          f"on {DEVICE} ───")

    for epoch in range(1, NUM_EPOCHS + 1):

        # ── Training phase ──────────────────────────────────────────────────
        model.train()
        epoch_train_loss = 0.0
        epoch_train_correct = 0
        epoch_train_total   = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_train_loss    += loss.item() * X_batch.size(0)
            preds                = logits.argmax(dim=1)
            epoch_train_correct += (preds == y_batch).sum().item()
            epoch_train_total   += X_batch.size(0)

        train_loss = epoch_train_loss    / epoch_train_total
        train_acc  = epoch_train_correct / epoch_train_total

        # ── Validation phase ─────────────────────────────────────────────────
        model.eval()
        epoch_val_loss    = 0.0
        epoch_val_correct = 0
        epoch_val_total   = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                logits  = model(X_batch)
                loss    = criterion(logits, y_batch)

                epoch_val_loss    += loss.item() * X_batch.size(0)
                preds              = logits.argmax(dim=1)
                epoch_val_correct += (preds == y_batch).sum().item()
                epoch_val_total   += X_batch.size(0)

        val_loss = epoch_val_loss    / epoch_val_total
        val_acc  = epoch_val_correct / epoch_val_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch % 5 == 0 or epoch == 1:
            print(f"[mlp_model]  Epoch {epoch:>3}/{NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    print(f"[mlp_model] Training complete ({activation_name}).\n")
    return history


def save_loss_curves(history_relu, history_tanh, report_dir="report"):
    """
    STEP 5: Save loss and accuracy curve PNG files into the report/ directory.

    Two PNG files are saved:
        report/loss_curves.png    – training & validation loss for both models
        report/accuracy_curves.png – training & validation accuracy for both models

    Parameters
    ----------
    history_relu : dict – epoch history for the ReLU model
    history_tanh : dict – epoch history for the Tanh model
    report_dir   : str  – output directory path (created if it does not exist)
    """
    os.makedirs(report_dir, exist_ok=True)
    epochs = range(1, len(history_relu["train_loss"]) + 1)

    # ── Loss curves ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("MLP Loss Curves – ReLU vs Tanh", fontsize=14, fontweight="bold")

    for ax, history, name in zip(axes,
                                  [history_relu, history_tanh],
                                  ["ReLU", "Tanh"]):
        ax.plot(epochs, history["train_loss"], label="Train Loss",      color="steelblue")
        ax.plot(epochs, history["val_loss"],   label="Validation Loss",  color="tomato",
                linestyle="--")
        ax.set_title(f"MLP – {name} Activation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("CrossEntropy Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    loss_path = os.path.join(report_dir, "loss_curves.png")
    plt.savefig(loss_path, dpi=150)
    plt.close()
    print(f"[mlp_model] Loss curves saved -> {loss_path}")

    # ── Accuracy curves ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("MLP Accuracy Curves – ReLU vs Tanh", fontsize=14, fontweight="bold")

    for ax, history, name in zip(axes,
                                  [history_relu, history_tanh],
                                  ["ReLU", "Tanh"]):
        ax.plot(epochs, history["train_acc"], label="Train Accuracy",      color="steelblue")
        ax.plot(epochs, history["val_acc"],   label="Validation Accuracy",  color="tomato",
                linestyle="--")
        ax.set_title(f"MLP – {name} Activation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    acc_path = os.path.join(report_dir, "accuracy_curves.png")
    plt.savefig(acc_path, dpi=150)
    plt.close()
    print(f"[mlp_model] Accuracy curves saved -> {acc_path}")


def get_mlp_predictions(model, X_test):
    """
    STEP 6: Generate test-set predictions from a trained MLP model.

    Parameters
    ----------
    model  : nn.Sequential – trained MLP model
    X_test : numpy array of shape (1500, 784) – normalized test features

    Returns
    -------
    y_pred : numpy array of shape (1500,) – predicted class labels [0, 9]
    """
    model.eval()
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        logits = model(X_test_t)
        y_pred = logits.argmax(dim=1).cpu().numpy()
    return y_pred