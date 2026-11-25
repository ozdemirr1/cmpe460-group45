"""Accuracy and F1 for pairwise preferences.

The reward model scores both responses. To report Accuracy and F1 as a binary classification,
each test pair is shown in a fixed random order (A, B): label 1 = "A is preferred".
The model predicts 1 if r_A > r_B. Because the order is random, both classes have ~50% support.
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def preference_metrics(r_chosen, r_rejected, seed: int = 0):
    r_chosen, r_rejected = np.asarray(r_chosen), np.asarray(r_rejected)
    a_is_chosen = np.random.default_rng(seed).integers(0, 2, size=len(r_chosen)).astype(bool)
    r_a = np.where(a_is_chosen, r_chosen, r_rejected)
    r_b = np.where(a_is_chosen, r_rejected, r_chosen)
    y_true = a_is_chosen.astype(int)
    y_pred = (r_a > r_b).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "mean_margin": float(np.mean(r_chosen - r_rejected)),
    }
