"""
Title:       decision_tree.py
Author:      Sarper Sakmak
ID:          14008175400
Section:     2
Assignment:  CMPE 442 Programming Assignment-2
Description:
    - Implements two Decision Tree classifiers using scikit-learn:
        * Pre-pruned tree  : max_depth=5  (constrained to avoid overfitting)
        * Unconstrained tree: max_depth=None (grows until all leaves are pure)
    - Trains both models on the MNIST training subset.
    - Reports training accuracy and validation accuracy for each model in a
      formatted table to allow direct comparison and overfitting analysis.
    - Returns both trained models for final test-set evaluation in main.py.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Fix random seed for reproducibility
SEED = 14008175400 % 200   # seed = 0
np.random.seed(SEED)


def train_decision_trees(X_train, y_train, X_val, y_val):
    """
    STEP 1: Instantiate and train two DecisionTreeClassifier models.

    Model A – Pre-pruned (max_depth=5):
        Limits the tree depth to 5 levels. This acts as a regularization
        technique (pre-pruning) that trades some training accuracy for
        better generalization and reduced overfitting.

    Model B – Unconstrained (max_depth=None):
        Allows the tree to grow until every leaf is pure (gini=0).
        This typically leads to 100% training accuracy but significant
        overfitting, as the model memorizes the training data.

    Parameters
    ----------
    X_train : numpy array of shape (7000, 784) – training features
    y_train : numpy array of shape (7000,)     – training labels
    X_val   : numpy array of shape (1500, 784) – validation features
    y_val   : numpy array of shape (1500,)     – validation labels

    Returns
    -------
    dt_pruned       : trained DecisionTreeClassifier (max_depth=5)
    dt_unconstrained: trained DecisionTreeClassifier (max_depth=None)
    results         : dict with accuracy values for both models
    """
    print("[decision_tree] Training pre-pruned Decision Tree (max_depth=5)...")
    dt_pruned = DecisionTreeClassifier(
        max_depth=5,
        criterion="gini",
        random_state=SEED
    )
    dt_pruned.fit(X_train, y_train)

    print("[decision_tree] Training unconstrained Decision Tree (max_depth=None)...")
    dt_unconstrained = DecisionTreeClassifier(
        max_depth=None,
        criterion="gini",
        random_state=SEED
    )
    dt_unconstrained.fit(X_train, y_train)

    results = evaluate_decision_trees(
        dt_pruned, dt_unconstrained,
        X_train, y_train,
        X_val,   y_val
    )

    return dt_pruned, dt_unconstrained, results


def evaluate_decision_trees(dt_pruned, dt_unconstrained,
                             X_train, y_train, X_val, y_val):
    """
    STEP 2: Evaluate both Decision Tree models on the training and validation
            sets and print a formatted accuracy comparison table.

    Parameters
    ----------
    dt_pruned        : trained pre-pruned DecisionTreeClassifier
    dt_unconstrained : trained unconstrained DecisionTreeClassifier
    X_train, y_train : training features and labels
    X_val, y_val     : validation features and labels

    Returns
    -------
    results : dict containing train/val accuracies for both models
              Keys: 'pruned_train', 'pruned_val',
                    'unconstrained_train', 'unconstrained_val'
    """
    pruned_train_acc        = accuracy_score(y_train, dt_pruned.predict(X_train))
    pruned_val_acc          = accuracy_score(y_val,   dt_pruned.predict(X_val))
    unconstrained_train_acc = accuracy_score(y_train, dt_unconstrained.predict(X_train))
    unconstrained_val_acc   = accuracy_score(y_val,   dt_unconstrained.predict(X_val))

    print("\n[decision_tree] ─── Accuracy Comparison Table ───────────────────────")
    print(f"[decision_tree]  {'Model':<30} {'Train Acc':>10} {'Val Acc':>10}")
    print(f"[decision_tree]  {'─'*30} {'─'*10} {'─'*10}")
    print(f"[decision_tree]  {'Pre-pruned (max_depth=5)':<30} "
          f"{pruned_train_acc:>10.4f} {pruned_val_acc:>10.4f}")
    print(f"[decision_tree]  {'Unconstrained (max_depth=None)':<30} "
          f"{unconstrained_train_acc:>10.4f} {unconstrained_val_acc:>10.4f}")
    print("[decision_tree] ────────────────────────────────────────────────────────\n")

    results = {
        "pruned_train"        : pruned_train_acc,
        "pruned_val"          : pruned_val_acc,
        "unconstrained_train" : unconstrained_train_acc,
        "unconstrained_val"   : unconstrained_val_acc,
    }
    return results


def get_decision_tree_predictions(dt_pruned, dt_unconstrained, X_test):
    """
    STEP 3: Generate test-set predictions from both trained Decision Tree models.

    Parameters
    ----------
    dt_pruned        : trained pre-pruned DecisionTreeClassifier
    dt_unconstrained : trained unconstrained DecisionTreeClassifier
    X_test           : numpy array of shape (1500, 784) – test features

    Returns
    -------
    y_pred_pruned        : predicted labels from the pre-pruned tree
    y_pred_unconstrained : predicted labels from the unconstrained tree
    """
    print("[decision_tree] Generating test-set predictions...")
    y_pred_pruned        = dt_pruned.predict(X_test)
    y_pred_unconstrained = dt_unconstrained.predict(X_test)
    return y_pred_pruned, y_pred_unconstrained