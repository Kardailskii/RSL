"""Проверка, что найденная «кисть» — действительно рука, а не лицо/фон.

Использует готовый классификатор кропов 64x64 (`hand_crop_classifier.pt`),
который обучался отличать кисть от лица и фона (точность 0.97).
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "hand_crop_classifier.pt")
DEFAULT_MIN_PROB = 0.35


class HandCropNet(nn.Module):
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


class HandVerifier:
    """P(рука) для кропа вокруг точек кисти; низкая вероятность = ложная детекция."""

    def __init__(self, model_path=DEFAULT_MODEL, min_prob=DEFAULT_MIN_PROB, device="cpu"):
        self.min_prob = float(min_prob)
        self.device = torch.device(device)
        self.net = None
        if not os.path.exists(model_path):
            return
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        net = HandCropNet()
        net.load_state_dict(ck["state_dict"])
        net.eval().to(self.device)
        self.net = net

    def prob(self, frame, kpts):
        if self.net is None or frame is None or kpts is None:
            return None
        h, w = frame.shape[:2]
        xy = np.asarray(kpts, np.float32)[:, :2]
        x1, y1 = xy.min(axis=0)
        x2, y2 = xy.max(axis=0)
        side = max(x2 - x1, y2 - y1) * 1.3
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        x1 = int(max(0, cx - side / 2)); y1 = int(max(0, cy - side / 2))
        x2 = int(min(w, cx + side / 2)); y2 = int(min(h, cy + side / 2))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        crop = cv2.resize(frame[y1:y2, x1:x2], (64, 64))
        arr = crop[..., ::-1].astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)[None].to(self.device)
        with torch.inference_mode():
            return float(torch.sigmoid(self.net(tensor))[0])

    def ok(self, frame, kpts):
        p = self.prob(frame, kpts)
        return p is None or p >= self.min_prob


_VERIFIER = None


def get_verifier(min_prob=DEFAULT_MIN_PROB):
    global _VERIFIER
    if _VERIFIER is None:
        _VERIFIER = HandVerifier(min_prob=min_prob)
    return _VERIFIER
