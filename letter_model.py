# -*- coding: utf-8 -*-
"""Модель-классификатор дактильных букв РЖЯ (общая для обучения и приложения).

train.py использует её для обучения, pose_hands.py — для живого распознавания.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import letter_features as lf


class LetterNet(nn.Module):
    """BiLSTM по кадрам + mean/max пулинг -> 33 класса букв."""

    def __init__(self, n_classes, in_dim=lf.FEATURE_DIM, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(pooled)


class TransformerNet(nn.Module):
    """Transformer Encoder по кадрам (CLS-токен) -> 33 класса букв.

    Внимание смотрит на все кадры сразу и само выбирает важные моменты
    (пик движения для Й/Щ, отличия формы для Л/П). patch — сколько подряд
    идущих кадров склеивать в один токен (меньше токенов = быстрее).
    """

    def __init__(self, n_classes, in_dim=lf.FEATURE_DIM, hidden=192, layers=3,
                 heads=4, dropout=0.3, patch=1, max_len=512):
        super().__init__()
        self.patch = max(1, int(patch))
        self.proj = nn.Linear(in_dim * self.patch, hidden)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        b, t, d = x.shape
        p = self.patch
        if t % p != 0:                     # на всякий случай ровняем длину
            t2 = (t // p) * p
            x = x[:, :t2]
            t = t2
        if p > 1:
            x = x.reshape(b, t // p, d * p)
        x = self.proj(x)
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1)
        x = x + self.pos[:, :x.shape[1]]
        out = self.norm(self.encoder(x))
        return self.head(out[:, 0])


def build_letter_net(n_classes, in_dim, arch="lstm", hidden=192, layers=2,
                     dropout=0.3, heads=4, patch=1):
    """Собрать модель по имени архитектуры (для обучения и загрузки чекпоинта)."""
    if arch == "transformer":
        return TransformerNet(n_classes, in_dim=in_dim, hidden=hidden, layers=layers,
                              heads=heads, dropout=dropout, patch=patch)
    return LetterNet(n_classes, in_dim=in_dim, hidden=hidden, layers=layers, dropout=dropout)


def load_letter_model(path, device="cpu"):
    """Загрузить чекпоинт (одиночную модель или ансамбль). -> models, labels, cfg."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    labels = list(ckpt.get("labels") or ckpt.get("classes"))
    specs = ckpt.get("models") or [{"state_dict": ckpt["state_dict"]}]
    models = []
    for spec in specs:
        model = build_letter_net(
            len(labels), in_dim=cfg["feature_dim"],
            arch=cfg.get("arch", "lstm"),
            hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"],
            heads=cfg.get("heads", 4), patch=cfg.get("patch", 1)).to(device)
        model.load_state_dict(spec["state_dict"])
        model.eval()
        models.append(model)
    return models, labels, cfg


class PairNet(nn.Module):
    """Бинарный уточнитель для пары похожих букв (например, Ш/Щ)."""

    def __init__(self, in_dim=lf.FEATURE_DIM, hidden=96, layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(pooled)


def load_pair_model(path, device="cpu"):
    """Загрузить бинарный уточнитель пары. -> models, classes, cfg."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    classes = list(ckpt["classes"])
    specs = ckpt.get("models") or [{"state_dict": ckpt["state_dict"]}]
    models = []
    for spec in specs:
        model = PairNet(in_dim=cfg["feature_dim"], hidden=cfg["hidden"],
                        layers=cfg["layers"], dropout=cfg["dropout"]).to(device)
        model.load_state_dict(spec["state_dict"])
        model.eval()
        models.append(model)
    return models, classes, cfg


@torch.inference_mode()
def predict_pair(models, window, device="cpu"):
    """Вероятность ВТОРОГО класса пары (например, Щ), усреднённая по ансамблю."""
    x = torch.from_numpy(np.asarray(window, np.float32)[None]).to(device)
    probs = [torch.softmax(m(x), dim=1)[0, 1].item() for m in models]
    return float(np.mean(probs))


@torch.inference_mode()
def predict_proba(models, window, device="cpu"):
    """window: (T, 43) признаки окна -> вероятности (C,) усреднённые по ансамблю."""
    x = torch.from_numpy(np.asarray(window, np.float32)[None]).to(device)
    probs = [torch.softmax(m(x), dim=1)[0].cpu().numpy() for m in models]
    return np.mean(probs, axis=0)
