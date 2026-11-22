# -*- coding: utf-8 -*-
"""MLP-версия word-vs-letter gate на кэше признаков encoder.

Линейный gate: tools/train_word_gate.py. Здесь — нелинейный, с экспортом
в torch-тензоры для live. Запуск после `train_word_gate.py --refresh`:
    python tools/train_word_gate_mlp.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FEATURES = os.path.join(ROOT, "cache", "word_gate_features.npz")
OUT = os.path.join(ROOT, "models", "word_gate_mlp.pt")


def main():
    z = np.load(FEATURES)
    Xtr, ytr = z["xtr"], z["ytr"]
    Xva, yva = z["xva"], z["yva"]
    Xte, yte = z["xte"], z["yte"]
    print("shapes", Xtr.shape, Xva.shape, Xte.shape)

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3,
                      max_iter=800, early_stopping=True,
                      validation_fraction=0.1, n_iter_no_change=20,
                      random_state=42))
    clf.fit(Xtr, ytr)
    scaler, mlp = clf[0], clf[-1]
    for name, x, y in (("val", Xva, yva), ("test", Xte, yte)):
        p = clf.predict_proba(x)[:, 1]
        print(name, "AUC", round(float(roc_auc_score(y, p)), 4))
        for th in (0.01, 0.03, 0.05, 0.1, 0.2, 0.5):
            pred = p >= th
            tpr = float((pred & (y == 1)).sum() / max((y == 1).sum(), 1))
            fpr = float((pred & (y == 0)).sum() / max((y == 0).sum(), 1))
            print(f"  th={th:.2f} keep {tpr:.3f} false {fpr:.3f}")

    weights = [torch.tensor(w, dtype=torch.float32) for w in mlp.coefs_]
    biases = [torch.tensor(b, dtype=torch.float32) for b in mlp.intercepts_]
    torch.save({"arch": "mlp_word_gate",
                "mean": torch.tensor(scaler.mean_, dtype=torch.float32),
                "scale": torch.tensor(scaler.scale_, dtype=torch.float32),
                "weights": weights, "biases": biases,
                "threshold": 0.03}, OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
