"""Распознаватель слов под capture2: признаки v3 (48/35/57), окно 128.

Принимает кадр целиком (dict из PersonCapture.step), сам раскладывает руки по
слотам 0/1, копит буфер и отдаёт слово только после устойчивого совпадения.
"""

from __future__ import annotations

import os

import numpy as np
import torch

import pose_tokens as pt
from rsl2 import body_rel
from multi_task_model import UnifiedPoseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "rsl2_words_a0.pt")


class WordLive:
    def __init__(self, model_path=DEFAULT_MODEL, window=None, stride=3,
                 conf_threshold=0.5, stable=2, device=None, smooth=0.6,
                 pad="end", min_eval=16, min_hand_ratio=0.5, min_motion=0.04):
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = dict(ck.get("config") or {})
        self.labels = list(ck["labels"])
        self.frames = int(window or cfg.get("frames", 128))
        self.use_face = bool(cfg.get("face", True))
        self.z_mode = str(cfg.get("z", "none"))
        pt.HAND_FEAT_DIM = (54 if self.z_mode == "win" else 60 if self.z_mode == "zone"
                            else 48 if self.z_mode == "none" else 69)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_cfg = dict(d_model=192, layers=4, heads=4, dropout=0.3,
                         max_frames=self.frames, body_coef_word=0.5,
                         body_coef_letter=1.0, face_coef=1.0)
        model_cfg.update({k: v for k, v in cfg.items()
                          if k in ("d_model", "layers", "heads", "dropout",
                                   "body_coef_word", "body_coef_letter", "face_coef")})
        self.model = UnifiedPoseModel(len(self.labels), 33, **model_cfg).to(self.device)
        self.model.load_state_dict(ck["state_dict"], strict=False)
        self.model.eval()
        self.stride = max(1, int(stride))
        self.conf_threshold = float(conf_threshold)
        self.stable = max(1, int(stable))
        self.smooth = float(smooth)
        self.pad = pad
        self.min_eval = max(1, int(min_eval))
        self.min_hand_ratio = float(min_hand_ratio)
        self.min_motion = float(min_motion)
        self.buf = []
        self.zones = []
        self.hist = []
        self.ema = None
        self.frame_i = 0

    def reset(self):
        self.buf = []
        self.zones = []
        self.hist = []
        self.ema = None
        self.frame_i = 0

    def _z_block(self, kpts, world):
        if self.z_mode == "image":
            palm = float(np.hypot(*(kpts[9, :2] - kpts[0, :2])))
            if palm < 1e-3:
                return None
            return (kpts[:, 2] / palm).astype(np.float32)
        palm = float(np.linalg.norm(world[9] - world[0]))
        if palm < 1e-6:
            return None
        return (world[:, 2] / palm).astype(np.float32)

    def _features(self, st, width, height):
        dim = (54 if self.z_mode == "win" else 60 if self.z_mode == "zone"
               else 48 if self.z_mode == "none" else 69)
        zb_all = (body_rel.zone_features(st["hands"], st["present"], st["body"],
                                          st["body_present"], width, height)
                  if self.z_mode in ("zone", "win") else None)
        self._last_zone = zb_all
        hf = np.zeros((2, dim), np.float32)
        hm = np.zeros(2, np.float32)
        for s in range(2):
            if st["present"][s] > 0.5:
                f = pt.hand_features(st["hands"][s], width, height)
                if f[47] > 0.5:
                    f = f[:48]
                    if self.z_mode == "zone":
                        f = np.concatenate([f, zb_all[s]])
                    elif self.z_mode == "win":
                        f = np.concatenate([f, np.zeros(6, np.float32)])
                    elif self.z_mode != "none":
                        zb = self._z_block(st["hands"][s], st["world"][s])
                        if zb is None:
                            continue
                        f = np.concatenate([f, zb])
                    hf[s] = f
                    hm[s] = 1.0
        bf = np.zeros(pt.BODY_FEAT_DIM, np.float32)
        bm = 0.0
        if st["body_present"] > 0.5:
            f = pt.body_features(st["body"], width, height)
            if f[-1] > 0.5:
                bf = f
                bm = 1.0
        ff = np.zeros(pt.FACE_FEAT_DIM, np.float32)
        fm = 0.0
        if self.use_face:
            if st.get("face57") is not None:
                ff = np.asarray(st["face57"], np.float32)
                fm = float(st.get("face_mask", 1.0))
            elif st.get("face") is not None:
                ff = pt.face_features(st["face"])
                fm = 1.0
        return hf, hm, bf, bm, ff, fm

    def _infer(self):
        seq = self.buf
        if self.z_mode == "win" and self.zones:
            agg = body_rel.aggregate(np.asarray(self.zones, np.float32))
            fixed = []
            for a in seq[::-1][:len(self.zones)][::-1]:
                hf = a[0].copy()
                hf[:, 48:54] = agg
                fixed.append((hf, a[1], a[2], a[3], a[4], a[5]))
            seq = fixed + seq[len(fixed):]
        if len(seq) < self.frames:
            fill = self.frames - len(seq)
            if self.pad == "end":
                seq = seq + [seq[-1]] * fill
            else:
                seq = [seq[0]] * fill + seq
        hands = torch.from_numpy(np.stack([a[0] for a in seq]))[None].to(self.device)
        hm = torch.from_numpy(np.stack([a[1] for a in seq]))[None].to(self.device)
        body = torch.from_numpy(np.stack([a[2] for a in seq]))[None].to(self.device)
        bm = torch.from_numpy(np.asarray([a[3] for a in seq], np.float32))[None].to(self.device)
        face = torch.from_numpy(np.stack([a[4] for a in seq]))[None].to(self.device)
        fm = torch.from_numpy(np.asarray([a[5] for a in seq], np.float32))[None].to(self.device)
        task = torch.zeros(1, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = self.model(hands, hm, body, bm, face, fm, task)["word"]
            probs = torch.softmax(logits, 1)[0].cpu().numpy()
        if self.ema is None:
            self.ema = probs
        else:
            self.ema = self.smooth * self.ema + (1.0 - self.smooth) * probs
        return self.ema

    def _gesture_present(self):
        seq = self.buf
        if not seq:
            return False
        ratio = float(np.mean([1.0 if a[1].sum() > 0 else 0.0 for a in seq]))
        if ratio < self.min_hand_ratio:
            return False
        motion = 0.0
        for s in range(2):
            pts = [(float(a[0][s][42]), float(a[0][s][43])) for a in seq if a[1][s] > 0.5]
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            dev = max(max(xs) - min(xs), max(ys) - min(ys))
            motion = max(motion, dev)
        return motion >= self.min_motion

    def update_frame(self, st, width, height):
        self.frame_i += 1
        self.buf.append(self._features(st, width, height))
        if self.z_mode == "win":
            self.zones.append(self._last_zone)
            if len(self.zones) > self.frames:
                self.zones = self.zones[-self.frames:]
        if len(self.buf) > self.frames:
            self.buf = self.buf[-self.frames:]
        if len(self.buf) < self.min_eval or self.frame_i % self.stride:
            return None
        if not self._gesture_present():
            self.hist = []
            self.ema = None
            return None
        probs = self._infer()
        k = min(5, len(probs))
        order = np.argsort(-probs)[:k]
        top1 = int(order[0])
        conf = float(probs[top1])
        self.hist.append(top1)
        if len(self.hist) > self.stable:
            self.hist = self.hist[-self.stable:]
        top5 = tuple((self.labels[int(i)], float(probs[int(i)])) for i in order)
        if self.labels[top1] == "нет жеста":
            self.hist = []
            self.ema = None
            return None
        if conf < self.conf_threshold:
            return None
        if len(self.hist) < self.stable or len(set(self.hist)) != 1:
            return None
        self.hist = []
        return {"word": self.labels[top1], "conf": conf, "top5": top5}
