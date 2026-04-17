"""
Title:       main.py
Author:      Sarper Sakmak
ID:          14008175400
Section:     2
Assignment:  CMPE 442 Programming Assignment-2
Description:
    - Entry point that orchestrates the full CMPE 442 Assignment-2 pipeline.
    - STEP 1: Loads, subsets, splits, and normalizes the MNIST-784 dataset
              via data_utils.get_mnist_data().
    - STEP 2: Trains two Decision Tree classifiers (pre-pruned and unconstrained)
              via decision_tree.train_decision_trees() and prints an accuracy table.
    - STEP 3: Builds and trains two MLP models (ReLU and Tanh activations)
              via mlp_model.build_relu_model(), mlp_model.build_tanh_model(),
              and mlp_model.train_mlp().
    - STEP 4: Saves MLP loss and accuracy curve PNG files into the report/ folder
              via mlp_model.save_loss_curves().
    - STEP 5: Evaluates all four models on the held-out test set and prints a
              final comparison table showing Accuracy, Precision, Recall, and
              F1-score computed with sklearn.metrics.
"""

import os
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

import data_utils
import decision_tree
import mlp_model

# Fix random seed for top-level reproducibility
SEED = 14008175400 % 200   # seed = 0
np.random.seed(SEED)


def print_metrics_table(model_names, y_test, predictions_list):
    """
    STEP 5 helper: Print a formatted table of Accuracy, Precision, Recall,
                   and F1-score for each model evaluated on the test set.

    Parameters
    ----------
    model_names      : list of str – human-readable model identifiers
    y_test           : numpy array – true test labels
    predictions_list : list of numpy arrays – predicted labels per model
    """
    col_w = 30
    print("\n[main] ─── Final Test-Set Evaluation ────────────────────────────────────────────")
    print(f"[main]  {'Model':<{col_w}} {'Accuracy':>10} {'Precision':>10} "
          f"{'Recall':>10} {'F1-Score':>10}")
    print(f"[main]  {'─'*col_w} {'─'*10} {'─'*10} {'─'*10} {'─'*10}")

    for name, y_pred in zip(model_names, predictions_list):
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred,    average="weighted", zero_division=0)
        f1   = f1_score(y_test, y_pred,        average="weighted", zero_division=0)
        print(f"[main]  {name:<{col_w}} {acc:>10.4f} {prec:>10.4f} "
              f"{rec:>10.4f} {f1:>10.4f}")

    print("[main] ─────────────────────────────────────────────────────────────────────────\n")


def main():
    """
    STEP 1-5: Full pipeline entry point.
    Calls each module in order, prints progress to console, saves PNGs,
    and ends with the final test-set metric table.
    """
    print("=" * 70)
    print("  CMPE 442 Programming Assignment-2")
    print("  Author  : Sarper Sakmak  |  ID: 14008175400  |  Section: 2")
    print("=" * 70)

    # ── STEP 1: Data preparation ─────────────────────────────────────────────
    print("\n[main] ── STEP 1: Loading and preparing MNIST data ──")
    X_train, X_val, X_test, y_train, y_val, y_test = data_utils.get_mnist_data()

    # ── STEP 2: Decision Tree training and validation ─────────────────────────
    print("\n[main] ── STEP 2: Training Decision Trees ──")
    dt_pruned, dt_unconstrained, dt_results = decision_tree.train_decision_trees(
        X_train, y_train, X_val, y_val
    )

    # ── STEP 3: MLP training (ReLU and Tanh) ─────────────────────────────────
    print("\n[main] ── STEP 3: Training MLP models ──")
    train_loader, val_loader = mlp_model.make_data_loaders(
        X_train, y_train, X_val, y_val
    )

    relu_model = mlp_model.build_relu_model()
    history_relu = mlp_model.train_mlp(relu_model, train_loader, val_loader, "ReLU")

    tanh_model = mlp_model.build_tanh_model()
    history_tanh = mlp_model.train_mlp(tanh_model, train_loader, val_loader, "Tanh")

    # ── STEP 4: Save loss and accuracy curve PNGs ────────────────────────────
    print("\n[main] ── STEP 4: Saving loss curves to report/ ──")
    os.makedirs("report", exist_ok=True)
    mlp_model.save_loss_curves(history_relu, history_tanh, report_dir="report")

    # ── STEP 5: Final test-set evaluation ────────────────────────────────────
    print("\n[main] ── STEP 5: Final Test-Set Evaluation ──")

    y_pred_pruned, y_pred_unconstrained = decision_tree.get_decision_tree_predictions(
        dt_pruned, dt_unconstrained, X_test
    )
    y_pred_relu = mlp_model.get_mlp_predictions(relu_model, X_test)
    y_pred_tanh = mlp_model.get_mlp_predictions(tanh_model, X_test)

    model_names = [
        "Decision Tree (max_depth=5)",
        "Decision Tree (max_depth=None)",
        "MLP – ReLU",
        "MLP – Tanh",
    ]
    predictions = [
        y_pred_pruned,
        y_pred_unconstrained,
        y_pred_relu,
        y_pred_tanh,
    ]

    print_metrics_table(model_names, y_test, predictions)

    # ── Summary of MLP final epoch stats ─────────────────────────────────────
    print("[main] ── MLP Final Epoch Summary ──────────────────────────────────────────────")
    print(f"[main]  ReLU -> Train Acc: {history_relu['train_acc'][-1]:.4f}, "
          f"Val Acc: {history_relu['val_acc'][-1]:.4f}")
    print(f"[main]  Tanh -> Train Acc: {history_tanh['train_acc'][-1]:.4f}, "
          f"Val Acc: {history_tanh['val_acc'][-1]:.4f}")
    print("[main] ─────────────────────────────────────────────────────────────────────────")
    print("\n[main] Pipeline complete. Check the report/ folder for PNG plots.")
    print("=" * 70)


if __name__ == "__main__":
    main()