# -*- coding: utf-8 -*-
"""Общий pose-encoder и классификатор слов на 24 класса.

Архитектура:
    part-токены: левая кисть / правая кисть / тело;
    projection -> part + temporal embeddings -> Transformer (4 слоя, d_model 192);
    покадровое объединение частей -> mean/max pooling -> word head.

Позже этот же encoder используется для letter-head и CTC.
"""
from __future__ import annotations

import json

import torch
import torch.nn as nn

import pose_tokens as pt


class PoseEncoder(nn.Module):
    def __init__(self, d_model=192, layers=4, heads=4, dropout=0.2,
                 max_frames=128):
        super().__init__()
        self.d_model = d_model
        self.hand_proj = nn.Linear(pt.HAND_FEAT_DIM, d_model)
        self.body_proj = nn.Linear(pt.BODY_FEAT_DIM, d_model)
        self.part = nn.Parameter(torch.zeros(pt.PARTS, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_frames, d_model))
        nn.init.trunc_normal_(self.part, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, hands, hand_mask, body, body_mask):
        """hands (B,T,2,48), hand_mask (B,T,2), body (B,T,35), body_mask (B,T)."""
        b, t, _, _ = hands.shape
        h = self.hand_proj(hands)                     # B,T,2,D
        bf = self.body_proj(body)                     # B,T,D
        # part embeddings
        h = h + self.part[:2].view(1, 1, 2, -1)
        bf = bf + self.part[2].view(1, 1, -1)
        # temporal embedding
        pos = self.pos[:, :t].view(1, t, 1, -1)
        h = h + pos
        bf = bf + pos.view(1, t, -1)
        # B,T,3,D
        x = torch.cat([h, bf.unsqueeze(2)], dim=2).reshape(b, t * pt.PARTS, self.d_model)
        x = self.drop(x)
        x = self.norm(self.encoder(x))
        x = x.view(b, t, pt.PARTS, self.d_model)
        # покадровое объединение частей по маскам
        w = torch.stack([hand_mask[..., 0], hand_mask[..., 1], body_mask], dim=-1)
        w = w.unsqueeze(-1)
        denom = w.sum(dim=2).clamp_min(1e-6)
        frame = (x * w).sum(dim=2) / denom
        frame_mask = (w.sum(dim=2).squeeze(-1) > 0).float()
        return frame, frame_mask

    def frame_features(self, hands, hand_mask, body, body_mask):
        return self.forward(hands, hand_mask, body, body_mask)


class UnifiedPoseEncoder(nn.Module):
    """Общий encoder для слов и букв: 2 кисти + body + face.

    `task` — (B,) long: 0=word, 1=letter. Коэффициент body применяется
    к word/letter отдельно; face — общий.
    """

    def __init__(self, d_model=192, layers=4, heads=4, dropout=0.2,
                 max_frames=128, body_coef_word=0.5, body_coef_letter=1.0,
                 face_coef=1.0):
        super().__init__()
        self.d_model = d_model
        self.hand_proj = nn.Linear(pt.HAND_FEAT_DIM, d_model)
        self.body_proj = nn.Linear(pt.BODY_FEAT_DIM, d_model)
        self.face_proj = nn.Linear(pt.FACE_FEAT_DIM, d_model)
        self.part = nn.Parameter(torch.zeros(4, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_frames, d_model))
        nn.init.trunc_normal_(self.part, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("body_coef", torch.tensor(
            [float(body_coef_word), float(body_coef_letter)], dtype=torch.float32))
        self.register_buffer("face_coef", torch.tensor(float(face_coef)))

    def forward(self, hands, hand_mask, body, body_mask, face, face_mask, task):
        b, t, _, _ = hands.shape
        h = self.hand_proj(hands)
        bf = self.body_proj(body)
        ff = self.face_proj(face)
        coef = self.body_coef[task].view(b, 1, 1)
        bf = bf * coef
        ff = ff * self.face_coef
        h = h + self.part[:2].view(1, 1, 2, -1)
        bf = bf + self.part[2].view(1, 1, -1)
        ff = ff + self.part[3].view(1, 1, -1)
        pos = self.pos[:, :t].view(1, t, 1, -1)
        h = h + pos
        bf = bf + pos.view(1, t, -1)
        ff = ff + pos.view(1, t, -1)
        x = torch.cat([h, bf.unsqueeze(2), ff.unsqueeze(2)], dim=2)
        x = x.reshape(b, t * 4, self.d_model)
        x = self.norm(self.encoder(self.drop(x)))
        x = x.view(b, t, 4, self.d_model)
        w = torch.stack([hand_mask[..., 0], hand_mask[..., 1], body_mask,
                         face_mask], dim=-1).unsqueeze(-1)
        frame = (x * w).sum(dim=2) / w.sum(dim=2).clamp_min(1e-6)
        frame_mask = (w.sum(dim=2).squeeze(-1) > 0).float()
        return frame, frame_mask


class TaskAdapter(nn.Module):
    def __init__(self, in_dim, out_dim=None, bottleneck=64, dropout=0.2):
        super().__init__()
        out_dim = out_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, bottleneck), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(bottleneck, out_dim),
        )
        self.norm = nn.LayerNorm(in_dim if in_dim == out_dim else out_dim)

    def forward(self, x):
        y = self.net(x)
        if x.shape[-1] == self.norm.normalized_shape[0]:
            y = x + y
        return self.norm(y)


class UnifiedPoseModel(nn.Module):
    def __init__(self, n_word, n_letter, d_model=192, layers=4, heads=4,
                 dropout=0.2, max_frames=128, body_coef_word=0.5,
                 body_coef_letter=1.0, face_coef=1.0, letter_temporal=False):
        super().__init__()
        self.encoder = UnifiedPoseEncoder(
            d_model=d_model, layers=layers, heads=heads, dropout=dropout,
            max_frames=max_frames, body_coef_word=body_coef_word,
            body_coef_letter=body_coef_letter, face_coef=face_coef)
        self.word_adapter = TaskAdapter(d_model * 2, bottleneck=64, dropout=dropout)
        self.letter_adapter = TaskAdapter(d_model * 2, bottleneck=64, dropout=dropout)
        self.word_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, n_word))
        self.letter_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, n_letter))
        self.letter_temporal = bool(letter_temporal)
        if self.letter_temporal:
            self.letter_gru = nn.GRU(d_model, d_model // 2, num_layers=1,
                                     batch_first=True, bidirectional=True)
            self.letter_att = nn.Linear(d_model, 1)

    def _pool(self, frame, frame_mask):
        m = frame_mask.unsqueeze(-1)
        mean = (frame * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
        mx = frame.masked_fill(m == 0, -1e4).max(dim=1).values
        mx = torch.where(frame_mask.sum(dim=1, keepdim=True) > 0, mx,
                         torch.zeros_like(mx))
        return torch.cat([mean, mx], dim=1)

    def _letter_pool(self, frame, frame_mask):
        x = frame * frame_mask.unsqueeze(-1)
        h, _ = self.letter_gru(x)
        att = self.letter_att(h).squeeze(-1)
        att = att.masked_fill(frame_mask == 0, -1e4)
        w = torch.softmax(att, dim=1) * frame_mask
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        mean = (h * w.unsqueeze(-1)).sum(dim=1)
        m = frame_mask.unsqueeze(-1)
        mx = h.masked_fill(m == 0, -1e4).max(dim=1).values
        mx = torch.where(frame_mask.sum(dim=1, keepdim=True) > 0, mx,
                         torch.zeros_like(mx))
        return torch.cat([mean, mx], dim=1)

    def forward(self, hands, hand_mask, body, body_mask, face, face_mask, task):
        frame, fm = self.encoder(hands, hand_mask, body, body_mask, face,
                                 face_mask, task)
        p = self._pool(frame, fm)
        lp = self._letter_pool(frame, fm) if self.letter_temporal else p
        return {"word": self.word_head(self.word_adapter(p)),
                "letter": self.letter_head(self.letter_adapter(lp)),
                "features": p}


class PoseClassifier(nn.Module):
    def __init__(self, n_classes, d_model=192, layers=4, heads=4,
                 dropout=0.2, max_frames=128):
        super().__init__()
        self.encoder = PoseEncoder(d_model=d_model, layers=layers, heads=heads,
                                   dropout=dropout, max_frames=max_frames)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, hands, hand_mask, body, body_mask):
        frame, frame_mask = self.encoder(hands, hand_mask, body, body_mask)
        m = frame_mask.unsqueeze(-1)
        mean = (frame * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
        mx = frame.masked_fill(m == 0, -1e4).max(dim=1).values
        mx = torch.where(frame_mask.sum(dim=1, keepdim=True) > 0, mx,
                         torch.zeros_like(mx))
        return self.head(torch.cat([mean, mx], dim=1))

    def frame_logits(self, hands, hand_mask, body, body_mask):
        """Для CTC в будущем: (B,T,D) признаки кадров."""
        return self.encoder(hands, hand_mask, body, body_mask)


def save_checkpoint(path, model, labels, config):
    torch.save({
        "state_dict": model.state_dict(),
        "labels": list(labels),
        "config": dict(config),
    }, path)


def load_classifier(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = PoseClassifier(len(ckpt["labels"]), **cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, list(ckpt["labels"]), cfg


def _self_test():
    b, t = 2, 96
    hands = torch.randn(b, t, 2, pt.HAND_FEAT_DIM)
    hm = torch.ones(b, t, 2)
    body = torch.randn(b, t, pt.BODY_FEAT_DIM)
    bm = torch.zeros(b, t)
    model = PoseClassifier(24)
    out = model(hands, hm, body, bm)
    print("logits:", tuple(out.shape), "params:",
          sum(p.numel() for p in model.parameters()))
    assert out.shape == (b, 24)
    frame, mask = model.encoder(hands, hm, body, bm)
    print("frame:", tuple(frame.shape), "mask:", tuple(mask.shape))
    assert frame.shape == (b, t, model.encoder.d_model)


if __name__ == "__main__":
    _self_test()
