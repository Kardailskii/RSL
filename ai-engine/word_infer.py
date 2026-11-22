# -*- coding: utf-8 -*-
"""Инференс слов на pose-токенах (live-поток).

Две модели:
- `WordRecognizer` — старая hands-only модель `models/word_pose_classifier.pt`;
- `UnifiedWordRecognizer` — общий encoder + word-head `models/unified_pose.pt`
  (2 кисти + body + face, body_coef_word=0.5).

Вход: кадры live-пайплайна, окно 96 кадров.
Выход: топ-1/топ-5 и событие слова после стабильных окон.
"""
from __future__ import annotations

import os
import time
from collections import deque

import numpy as np
import torch

import pose_tokens as pt
from multi_task_model import load_classifier

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(ROOT, "models", "word_pose_classifier.pt")
DEFAULT_UNIFIED_MODEL = os.path.join(ROOT, "models", "unified_pose.pt")
DEFAULT_WORD_GATE = next(
    (p for p in (os.path.join(ROOT, "models", "word_gate_mlp.pt"),
                 os.path.join(ROOT, "models", "word_gate.pt"))
     if os.path.exists(p)),
    os.path.join(ROOT, "models", "word_gate.pt"))


class UnifiedWordRecognizer:
    """Слова из unified-модели (общий encoder + word-head), body/face mask."""

    def __init__(self, model_path=DEFAULT_UNIFIED_MODEL, window=96, stride=3,
                 stable_windows=3, conf_threshold=0.60, cooldown_sec=1.2,
                 min_frames=16, gate_path=None, gate_threshold=0.002,
                 device=None):
        from multi_task_model import UnifiedPoseModel
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.labels = list(ckpt["word_labels"])
        self.model = UnifiedPoseModel(
            len(self.labels), len(ckpt["letter_labels"]), **cfg).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.window = int(window)
        self.stride = max(1, int(stride))
        self.stable_windows = max(1, int(stable_windows))
        self.conf_threshold = float(conf_threshold)
        self.cooldown_sec = float(cooldown_sec)
        self.min_frames = max(8, int(min_frames) if min_frames
                              else self.window // 4)
        self.buffer = deque(maxlen=self.window)
        self.probs = deque(maxlen=5)
        self.gate_probs = deque(maxlen=5)
        self.frame_i = 0
        self.stable_label = None
        self.stable_n = 0
        self.last_emit = None
        self.last_emit_t = 0.0
        self.no_hand_since = None
        self.last_letter_probs = None
        self.last_gate_prob = None
        self.gate_threshold = float(gate_threshold)
        self.gate_coef = None
        self.gate_weights = None
        self.gate_biases = None
        gate_path = gate_path or (DEFAULT_WORD_GATE
                                  if os.path.exists(DEFAULT_WORD_GATE) else "")
        if gate_path and os.path.exists(gate_path):
            g = torch.load(gate_path, map_location="cpu", weights_only=False)
            self.gate_mean = g["mean"].to(self.device)
            self.gate_scale = g["scale"].to(self.device)
            if g.get("arch") == "mlp_word_gate":
                self.gate_weights = [w.to(self.device) for w in g["weights"]]
                self.gate_biases = [b.to(self.device) for b in g["biases"]]
            else:
                self.gate_coef = g["coef"].to(self.device)
                self.gate_bias = g["bias"].to(self.device)
            if (self.gate_weights is None and self.gate_coef is not None
                    and self.gate_threshold < 0.01):
                self.gate_threshold = 0.03
                print("[WORDS] linear gate: порог поднят до 0.03")
            print(f"[WORDS] word-gate: {os.path.basename(gate_path)} "
                  f"(thr {self.gate_threshold:.3f})")

    def reset(self):
        self.buffer.clear()
        self.probs.clear()
        self.gate_probs.clear()
        self.stable_label = None
        self.stable_n = 0
        self.last_gate_prob = None

    def reset(self):
        self.buffer.clear()
        self.probs.clear()
        self.stable_label = None
        self.stable_n = 0

    @staticmethod
    def _pack_hands(hands):
        arr = np.zeros((2, 21, 3), np.float32)
        mask = np.zeros(2, np.float32)
        for slot, hand in enumerate(list(hands)[:2]):
            k = hand.get("kpts") if isinstance(hand, dict) else None
            if k is None:
                continue
            k = np.asarray(k, np.float32)
            if k.shape[0] != 21 or not np.isfinite(k[:, :2]).all():
                continue
            arr[slot] = k
            mask[slot] = 1.0
        return arr, mask

    def _predict(self, width, height):
        hs = np.stack([b[0] for b in self.buffer])
        ms = np.stack([b[1] for b in self.buffer])
        bodies = [b[2] for b in self.buffer]
        faces = [b[3] if len(b) > 3 else np.zeros(pt.FACE_FEAT_DIM, np.float32)
                 for b in self.buffer]
        fmasks = [b[4] if len(b) > 4 else 0.0 for b in self.buffer]
        t = len(hs)
        if any(b is not None for b in bodies):
            body = np.zeros((t, pt.BODY_POINTS, 3), np.float32)
            for i, b in enumerate(bodies):
                if b is not None:
                    body[i] = np.asarray(b, np.float32)[:pt.BODY_POINTS]
        else:
            body = None
        hf, hm, bf, bm = pt.clip_to_parts(hs, ms, body, width, height)
        hf, hm, bf, bm = pt.resample_parts(hf, hm, bf, bm, self.window)
        ff = np.stack(faces).astype(np.float32)
        fm = np.asarray(fmasks, np.float32)
        ff2, fm2 = pt.resample_parts(
            ff.reshape(t, 1, -1), fm.reshape(t, 1),
            np.zeros((t, 1, 1), np.float32), np.zeros(t, np.float32),
            self.window)[:2]
        ff, fm = ff2[:, 0, :], fm2[:, 0]
        x = torch.from_numpy(hf[None]).to(self.device)
        xm = torch.from_numpy(hm[None]).to(self.device)
        xb = torch.from_numpy(bf[None]).to(self.device)
        xbm = torch.from_numpy(bm[None]).to(self.device)
        xf = torch.from_numpy(ff[None]).to(self.device)
        xfm = torch.from_numpy(fm[None]).to(self.device)
        task = torch.zeros(1, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model(x, xm, xb, xbm, xf, xfm, task)
            self.last_letter_probs = torch.softmax(
                out["letter"][0], dim=0).cpu().numpy()
            self.last_gate_prob = None
            if self.gate_coef is not None or self.gate_weights is not None:
                f = (out["features"][0] - self.gate_mean) / self.gate_scale
                if self.gate_weights is not None:
                    for i, (w, b) in enumerate(zip(self.gate_weights,
                                                   self.gate_biases)):
                        f = f @ w + b
                        if i < len(self.gate_weights) - 1:
                            f = torch.relu(f)
                    logit = f.squeeze()
                else:
                    logit = f @ self.gate_coef + self.gate_bias
                self.last_gate_prob = float(torch.sigmoid(logit).item())
            return torch.softmax(out["word"][0], dim=0).cpu().numpy()

    def update(self, hands, body=None, face=None, width=640, height=480,
               now=None):
        now = time.perf_counter() if now is None else float(now)
        arr, mask = self._pack_hands(hands)
        if mask.max() < 0.5:
            if self.no_hand_since is None:
                self.no_hand_since = now
            elif now - self.no_hand_since > 0.35:
                self.reset()
            return None
        self.no_hand_since = None
        ff = pt.face_features(face)
        fm = 1.0 if ff[-1] > 0.5 else 0.0
        self.buffer.append((arr, mask, body, ff, fm))
        self.frame_i += 1
        if len(self.buffer) < self.min_frames or self.frame_i % self.stride:
            return None
        avg = self._predict(width, height)
        self.probs.append(avg)
        w = 0.7 ** np.arange(len(self.probs) - 1, -1, -1, dtype=np.float32)
        avg = np.average(np.stack(list(self.probs)), axis=0, weights=w)
        gate_ok = True
        if self.last_gate_prob is not None:
            self.gate_probs.append(self.last_gate_prob)
            gw = 0.7 ** np.arange(len(self.gate_probs) - 1, -1, -1,
                                  dtype=np.float32)
            gate_ok = (float(np.average(list(self.gate_probs), weights=gw))
                       >= self.gate_threshold)
        top = np.argsort(avg)[::-1][:5]
        label = self.labels[int(top[0])]
        conf = float(avg[top[0]])
        if label == self.stable_label:
            self.stable_n += 1
        else:
            self.stable_label, self.stable_n = label, 1
        if (self.stable_n >= self.stable_windows
                and conf >= self.conf_threshold and gate_ok
                and (label != self.last_emit
                     or now - self.last_emit_t >= self.cooldown_sec)):
            self.last_emit = label
            self.last_emit_t = now
            self.stable_n = 0
            return {"word": label, "conf": conf,
                    "top5": [(self.labels[int(i)], float(avg[i])) for i in top]}
        return None


class WordRecognizer:
    def __init__(self, model_path=DEFAULT_MODEL, window=96, stride=3,
                 stable_windows=3, conf_threshold=0.60, cooldown_sec=1.2,
                 device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.labels, cfg = load_classifier(model_path, self.device)
        self.window = int(window)
        self.stride = max(1, int(stride))
        self.stable_windows = max(1, int(stable_windows))
        self.conf_threshold = float(conf_threshold)
        self.cooldown_sec = float(cooldown_sec)
        self.buffer = deque(maxlen=self.window)
        self.probs = deque(maxlen=5)
        self.frame_i = 0
        self.stable_label = None
        self.stable_n = 0
        self.last_emit = None
        self.last_emit_t = 0.0
        self.no_hand_since = None

    def reset(self):
        self.buffer.clear()
        self.probs.clear()
        self.stable_label = None
        self.stable_n = 0

    @staticmethod
    def _pack_hands(hands):
        arr = np.zeros((2, 21, 3), np.float32)
        mask = np.zeros(2, np.float32)
        for slot, hand in enumerate(list(hands)[:2]):
            k = hand.get("kpts") if isinstance(hand, dict) else None
            if k is None:
                continue
            k = np.asarray(k, np.float32)
            if k.shape[0] != 21 or not np.isfinite(k[:, :2]).all():
                continue
            arr[slot] = k
            mask[slot] = 1.0
        return arr, mask

    def update(self, hands, body=None, width=640, height=480, now=None):
        """Добавить кадр. Вернуть событие {'word','conf','top5'} или None."""
        now = time.perf_counter() if now is None else float(now)
        arr, mask = self._pack_hands(hands)
        if mask.max() < 0.5:
            if self.no_hand_since is None:
                self.no_hand_since = now
            elif now - self.no_hand_since > 0.35:
                self.reset()
            return None
        self.no_hand_since = None
        self.buffer.append((arr, mask, None if body is None else np.asarray(body, np.float32)))
        self.frame_i += 1
        if len(self.buffer) < max(8, self.window // 4) or self.frame_i % self.stride:
            return None

        hs = np.stack([b[0] for b in self.buffer])
        ms = np.stack([b[1] for b in self.buffer])
        bodies = [b[2] for b in self.buffer]
        body_arr = np.stack(bodies) if all(b is not None for b in bodies) else None
        hf, hm, bf, bm = pt.clip_to_parts(hs, ms, body_arr, width=width, height=height)
        hf, hm, bf, bm = pt.resample_parts(hf, hm, bf, bm, self.window)
        x = torch.from_numpy(hf[None]).to(self.device)
        xm = torch.from_numpy(hm[None]).to(self.device)
        xb = torch.from_numpy(bf[None]).to(self.device)
        xbm = torch.from_numpy(bm[None]).to(self.device)
        with torch.inference_mode():
            logits = self.model(x, xm, xb, xbm)[0]
            probs = torch.softmax(logits, dim=0).cpu().numpy()
        self.probs.append(probs)
        w = 0.7 ** np.arange(len(self.probs) - 1, -1, -1, dtype=np.float32)
        avg = np.average(np.stack(list(self.probs)), axis=0, weights=w)
        top = np.argsort(avg)[::-1][:5]
        label = self.labels[int(top[0])]
        conf = float(avg[top[0]])

        if label == self.stable_label:
            self.stable_n += 1
        else:
            self.stable_label, self.stable_n = label, 1

        if (self.stable_n >= self.stable_windows
                and conf >= self.conf_threshold
                and (label != self.last_emit
                     or now - self.last_emit_t >= self.cooldown_sec)):
            self.last_emit = label
            self.last_emit_t = now
            self.stable_n = 0
            return {
                "word": label,
                "conf": conf,
                "top5": [(self.labels[int(i)], float(avg[i])) for i in top],
            }
        return None
