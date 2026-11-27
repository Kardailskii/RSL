"""Буквы в live: одна модель на 48-мерных признаках кистей."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

import pose_tokens as pt
from multi_task_model import UnifiedPoseModel


class LetterLive:
    def __init__(self, model_path="models/rsl2_letters.pt", window=None, device=None):
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        self.labels = [str(x) for x in ck["labels"]]
        cfg = dict(ck.get("config") or {})
        self.frames = int(window or cfg.get("frames", 24))
        self.z_mode = str(cfg.get("z", "none"))
        pt.HAND_FEAT_DIM = 48 + (21 if self.z_mode == "image" else 0)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = UnifiedPoseModel(len(self.labels), len(self.labels),
                                      d_model=192, layers=4, heads=4, dropout=0.3,
                                      max_frames=self.frames, body_coef_word=0.5,
                                      body_coef_letter=1.0).to(self.device)
        self.model.load_state_dict(ck["state_dict"], strict=False)
        self.model.eval()

    def features(self, kpts, width, height):
        dim = 48 + (21 if self.z_mode == "image" else 0)
        hf = np.zeros((2, dim), np.float32)
        hm = np.zeros(2, np.float32)
        if kpts is not None:
            f = pt.hand_features(kpts, width, height)
            if f[47] > 0.5:
                f = f[:48]
                if self.z_mode == "image":
                    k = np.asarray(kpts, np.float32)
                    palm = float(np.hypot(*(k[9, :2] - k[0, :2])))
                    if palm < 1e-3:
                        return hf, hm
                    f = np.concatenate([f, k[:, 2] / palm])
                hf[0] = f
                hm[0] = 1.0
        return hf, hm

    def predict_stable(self, seq, k=3, mode="majority"):
        if not seq:
            return []
        n = self.frames
        if len(seq) <= n:
            return self.predict(seq)
        starts = np.linspace(0, len(seq) - n, k).round().astype(int)
        raw = [self.predict_raw(seq[s:s + n]) for s in starts]
        raw = [v for v in raw if v]
        if not raw:
            return []
        if mode == "avg":
            acc = {}
            for v in raw:
                for lab, c in v:
                    acc[lab] = acc.get(lab, 0.0) + c
            top = sorted(acc.items(), key=lambda x: -x[1])[:5]
            top = [(lab, c / len(raw)) for lab, c in top]
            if top[0][0] == "нет буквы":
                return []
            return top
        if mode == "best":
            best = max(raw, key=lambda v: v[0][1])
            return [] if best[0][0] == "нет буквы" else best
        labels = [v[0][0] for v in raw]
        top_label, count = Counter(labels).most_common(1)[0]
        if count < 2:
            return []
        best = max((v for v in raw if v[0][0] == top_label), key=lambda v: v[0][1])
        if best[0][0] == "нет буквы":
            return []
        return best

    def predict_full(self, seq):
        """Один проход по всему сегменту — для динамических букв."""
        if not seq:
            return []
        idx = np.linspace(0, len(seq) - 1, self.frames).round().astype(int)
        top = self._predict_window([seq[i] for i in idx])
        if top and top[0][0] == "нет буквы":
            return []
        return top

    def predict(self, seq):
        top = self.predict_raw(seq)
        if top and top[0][0] == "нет буквы":
            return []
        return top

    def predict_raw(self, seq):
        if not seq:
            return []
        n = self.frames
        if len(seq) <= n:
            idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
            win = [seq[i] for i in idx]
        else:
            win, best_m = seq[:n], 1e9
            step = max(1, (len(seq) - n) // 8)
            for s in range(0, len(seq) - n + 1, step):
                part = seq[s:s + n]
                m = 0.0
                for side in range(2):
                    pts = [(f[0][side][42], f[0][side][43])
                           for f in part if f[1][side] > 0.5]
                    if len(pts) > 1:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        m = max(m, max(xs) - min(xs), max(ys) - min(ys))
                if m < best_m:
                    best_m, win = m, part
        return self._predict_window(win)

    def _predict_window(self, win):
        if not win:
            return []
        if float(np.mean([float(f[1][0]) for f in win])) < 0.5:
            return []
        hf = np.stack([f[0] for f in win])[None]
        hm = np.stack([f[1] for f in win])[None]
        bf = np.zeros((1, self.frames, pt.BODY_FEAT_DIM), np.float32)
        bm = np.zeros((1, self.frames), np.float32)
        ff = np.zeros((1, self.frames, pt.FACE_FEAT_DIM), np.float32)
        fm = np.zeros((1, self.frames), np.float32)
        with torch.inference_mode():
            hf_t = torch.from_numpy(hf).to(self.device)
            hm_t = torch.from_numpy(hm).to(self.device)
            bf_t = torch.from_numpy(bf).to(self.device)
            bm_t = torch.from_numpy(bm).to(self.device)
            ff_t = torch.from_numpy(ff).to(self.device)
            fm_t = torch.from_numpy(fm).to(self.device)
            task = torch.ones(1, dtype=torch.long, device=self.device)
            logits = self.model(hf_t, hm_t, bf_t, bm_t, ff_t, fm_t, task)["letter"]
            probs = torch.softmax(logits, 1)[0].cpu().numpy()
        order = np.argsort(-probs)[:5]
        return [(self.labels[int(i)], float(probs[int(i)])) for i in order]
