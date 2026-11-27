# -*- coding: utf-8 -*-
"""Онлайн-гибрид букв: CTC ищет пики, ансамбль 11 сетей классифицирует окно.

Отдельный ring-буфер кадров (их не чистит смена руки), CTC гоняется раз в
`eval_every` кадров, пики старше `lag` кадров отдаются ансамблю. Возвращает
буквы по мере готовности — их можно копить в строку.

Использование из pose_hands.py:

    hybrid = CtcLive()
    ...
    hybrid.push(lf.frame_feature(kpts, body))
    for idx, letter, conf in hybrid.poll():
        text += letter
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import letter_features as lf  # noqa: E402
import train_ctc as C  # noqa: E402
import eval_ensemble as E  # noqa: E402

CKPT = os.path.join(ROOT, "models", "ctc_continuous.pt")


def _load_ctc(device):
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                     layers=cfg["layers"], n_classes=cfg["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def _load_ensemble():
    """Группы весов как в приложении: [(имя, сети, вес, cfg), ...]."""
    groups, labels = [], None
    for name, filename, n_nets, weight in E.MODEL_FILES:
        models, glabels, cfg = E.load_group(filename, n_nets)
        if not models:
            continue
        if labels is None:
            labels = glabels
        if glabels == labels:
            groups.append((name, models, weight, cfg))
    return groups, labels


class CtcLive:
    """CTC-пики + ансамбль в реальном времени."""

    def __init__(self, th=0.5, refractory=3, left=10, right=30,
                 ctc_weight=0.3, n_frames=64, cap=480, eval_every=3,
                 lag=None, min_frames=16, device=None):
        self.th = th
        self.refractory = refractory
        self.left = left
        self.right = right
        self.ctc_weight = ctc_weight
        self.n_frames = n_frames
        self.cap = cap
        self.eval_every = max(1, eval_every)
        self.lag = right + 8 if lag is None else lag
        self.min_frames = min_frames
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model, self.ckpt = _load_ctc(self.device)
        self.blank = self.ckpt["config"]["blank"]
        self.groups, self.labels = _load_ensemble()
        if not self.groups:
            raise SystemExit("ctc_live: не удалось загрузить ансамбль букв")

        self.buf = []
        self.total = 0          # сколько кадров пришло всего
        self.base = 0           # глобальный индекс buf[0]
        self.last_peak = -10 ** 9
        self.last_poll = -10 ** 9
        self.last_emit = -10 ** 9

    # ---------- вход ----------
    def push(self, feat):
        """Добавить кадр (56 признаков, без velocity)."""
        f = np.asarray(feat, np.float32).reshape(-1)
        if f.shape[0] != lf.FRAME_DIM:
            raise ValueError(f"ожидался {lf.FRAME_DIM}-мерный кадр, пришёл {f.shape[0]}")
        self.buf.append(f)
        self.total += 1
        if len(self.buf) > self.cap:
            drop = len(self.buf) - self.cap
            del self.buf[:drop]
            self.base += drop

    def reset(self):
        self.buf.clear()
        self.base = self.total
        self.last_peak = self.last_emit = self.last_poll = -10 ** 9

    # ---------- классификация ----------
    def _classify(self, raw):
        x = lf.with_velocity(lf.resample(raw, self.n_frames))
        probs, wsum = None, 0.0
        with torch.inference_mode():
            for name, models, weight, _cfg in self.groups:
                xs = lf.to_hand_window(x) if name == "hand" else x
                xb = torch.from_numpy(np.ascontiguousarray(xs))[None]
                p = np.mean([torch.softmax(m(xb), 1)[0].cpu().numpy()
                             for m in models], axis=0)
                probs = p * weight if probs is None else probs + p * weight
                wsum += weight
        return probs / wsum

    # ---------- вывод ----------
    def poll(self):
        """Вернуть список (глобальный_индекс, буква, уверенность) для новых пиков."""
        if len(self.buf) < 40 or self.total - self.last_poll < self.eval_every:
            return []
        self.last_poll = self.total

        x = lf.with_velocity(np.stack(self.buf)).astype(np.float32)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(x)[None].to(self.device))[0]
        n_steps = logits.shape[0]
        peaks = np.asarray(C.peak_times(logits[None], torch.tensor([n_steps]),
                                        self.blank, th=self.th,
                                        refractory=self.refractory),
                           dtype=np.int64).reshape(-1)

        out = []
        probs_ctc = logits.softmax(-1).cpu().numpy()
        limit = self.total - self.lag          # пики, у которых уже есть будущее
        if os.environ.get("CTC_DEBUG"):
            print(f"[dbg] total={self.total} base={self.base} steps={n_steps} "
                  f"peaks={peaks.tolist()} last_emit={self.last_emit} "
                  f"limit={limit}", flush=True)
        for t in peaks:
            g = self.base + 2 * int(t)
            if g <= self.last_emit or g > limit:
                continue
            lo = max(0, (g - self.left) - self.base)
            hi = min(len(self.buf), (g + self.right) - self.base)
            if hi - lo < self.min_frames:
                continue
            raw = np.stack(self.buf[lo:hi])
            p = self._classify(raw)
            if self.ctc_weight > 0:
                pc = probs_ctc[t, :len(self.labels)].astype(np.float64)
                s = pc.sum()
                if s > 0:
                    pc = pc / s
                    p = (1.0 - self.ctc_weight) * p + self.ctc_weight * pc
            k = int(p.argmax())
            out.append((g, self.labels[k], float(p[k])))
            self.last_emit = g
        if peaks.size:
            self.last_peak = max(self.last_peak, self.base + 2 * int(peaks.max()))
        return out
