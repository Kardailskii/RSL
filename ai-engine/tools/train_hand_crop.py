# -*- coding: utf-8 -*-
"""Обучение маленького классификатора «рука / не рука» по кропам.

Нужен, чтобы отсекать ложные руки MediaPipe/YOLO на лице.
Вход: 64x64 BGR кроп. Выход: вероятность «это рука».

Запуск: python tools/train_hand_crop.py
Сохраняет models/hand_crop_classifier.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CROPS = os.path.join(ROOT, "data", "hand_crops")
OUT = os.path.join(ROOT, "models", "hand_crop_classifier.pt")


class HandCropNet(nn.Module):
    """Простая CNN: быстро на CPU, вход 64x64x3."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def augment(x, rng):
    """x: float32 (B,3,64,64) 0..1."""
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[3])
    if rng.random() < 0.7:
        x = x * rng.uniform(0.7, 1.3)
    if rng.random() < 0.5:
        x = torch.clamp(x + rng.uniform(-0.08, 0.08), 0, 1)
    return x


def load_split(name):
    z = np.load(os.path.join(CROPS, name + ".npz"))
    pos = z["pos"].astype(np.float32) / 255.0
    neg = z["neg"].astype(np.float32) / 255.0
    # BGR -> RGB, NHWC -> NCHW
    pos = torch.from_numpy(pos[..., ::-1].copy()).permute(0, 3, 1, 2)
    neg = torch.from_numpy(neg[..., ::-1].copy()).permute(0, 3, 1, 2)
    return pos, neg


def evaluate(model, pos, neg):
    model.eval()
    with torch.inference_mode():
        pp = torch.sigmoid(model(pos)).cpu().numpy()
        pn = torch.sigmoid(model(neg)).cpu().numpy()
    acc = ((pp > 0.5).mean() + (pn <= 0.5).mean()) / 2
    # ROC AUC
    order = np.argsort(np.concatenate([pp, pn]))
    ranks = np.empty(len(order), np.float32)
    ranks[order] = np.arange(len(order))
    auc = (ranks[:len(pp)].sum() - len(pp) * (len(pp) - 1) / 2) / (len(pp) * len(pn))
    return float(acc), float(auc), pp, pn


def main(argv=None):
    ap = argparse.ArgumentParser(description="Классификатор рука/не рука")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args(argv)

    pos_tr, neg_tr = load_split("train")
    pos_va, neg_va = load_split("val")
    print(f"train: {len(pos_tr)} рук / {len(neg_tr)} лиц | val: {len(pos_va)}/{len(neg_va)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HandCropNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(42)
    n = min(len(pos_tr), len(neg_tr))

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm_p = torch.randperm(len(pos_tr))
        perm_n = torch.randperm(len(neg_tr))
        steps = (n + args.batch - 1) // args.batch
        total_loss = 0.0
        for s in range(steps):
            idx_p = perm_p[s * args.batch:(s + 1) * args.batch]
            idx_n = perm_n[s * args.batch:(s + 1) * args.batch]
            xp = augment(pos_tr[idx_p].clone(), rng)
            xn = augment(neg_tr[idx_n].clone(), rng)
            x = torch.cat([xp, xn]).to(device)
            y = torch.cat([torch.ones(len(xp)), torch.zeros(len(xn))]).to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * len(x)
        acc, auc, _, _ = evaluate(model, pos_va.to(device), neg_va.to(device))
        print(f"  эпоха {epoch:2d}: loss {total_loss / (2 * steps * args.batch):.3f} "
              f"| val acc {acc:.3f} | AUC {auc:.3f}")

    acc, auc, pp, pn = evaluate(model, pos_va.to(device), neg_va.to(device))
    # подбор порога: максимум сбалансированной точности
    best_thr, best_score = 0.5, -1.0
    for thr in np.arange(0.2, 0.81, 0.02):
        score = ((pp > thr).mean() + (pn <= thr).mean()) / 2
        if score > best_score:
            best_thr, best_score = float(thr), float(score)
    print(f"\nИТОГ: val acc {acc:.3f} | AUC {auc:.3f} | порог {best_thr:.2f} "
          f"-> баланс. точность {best_score:.3f}")
    print(f"средняя вероятность: рука {pp.mean():.2f}, лицо {pn.mean():.2f}")

    model.eval().cpu()
    torch.save({
        "state_dict": model.state_dict(),
        "config": {"size": 64, "threshold": best_thr},
        "metrics": {"val_acc": acc, "auc": auc},
        "train_time": time.perf_counter() - t0,
    }, OUT)
    print("сохранено:", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
