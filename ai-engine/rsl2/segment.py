"""Сегментация жеста и выбор «буква или слово» — без тяжёлых зависимостей."""

from __future__ import annotations

import numpy as np

NULL = "нет жеста"


class Segmenter:
    def __init__(self, min_len=6, end_pause=6, max_len=120, still_after=3):
        self.min_len = int(min_len)
        self.end_pause = int(end_pause)
        self.max_len = int(max_len)
        self.still_after = int(still_after)
        self.frames = []
        self.idle = 0
        self.still = 0
        self.reason = ""

    def push(self, st, lm, has_hand, w, h):
        if has_hand:
            self.frames.append({"st": st, "lm": lm})
            self.idle = 0
            self.still = self.still + 1 if self._still(w, h) else 0
            if self.still >= self.still_after:
                self.reason = "still"
                return self._close()
        elif self.frames:
            self.idle += 1
            if self.idle >= self.end_pause:
                self.reason = "pause"
                return self._close()
        if self.frames and len(self.frames) >= self.max_len:
            self.reason = "max_len"
            return self._close()
        return None

    def _still(self, w, h):
        seg = [f["st"] for f in self.frames[-8:]]
        if sum(1 for st in seg if np.any(st["present"] > 0.5)) < 3:
            return False
        best = 0.0
        for s in range(2):
            pts = [(float(st["hands"][s][0][0]) / w, float(st["hands"][s][0][1]) / h)
                   for st in seg if st["present"][s] > 0.5]
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            best = max(best, max(xs) - min(xs), max(ys) - min(ys))
        return best < 0.012

    def flush(self):
        return self._close() if self.frames else None

    def _close(self):
        seg = self.frames
        reason = self.reason
        self.frames = []
        self.idle = 0
        self.still = 0
        self.reason = ""
        return (seg, reason) if len(seg) >= self.min_len else None


def motion_of(feats):
    best = 0.0
    for s in range(2):
        pts = [(f[0][s][42], f[0][s][43]) for f in feats if f[1][s] > 0.5]
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        best = max(best, max(xs) - min(xs), max(ys) - min(ys))
    return best


def min_motion(feats, n):
    if len(feats) <= n:
        return motion_of(feats)
    best = 1e9
    step = max(1, (len(feats) - n) // 6)
    for s in range(0, len(feats) - n + 1, step):
        best = min(best, motion_of(feats[s:s + n]))
    return best


def classify(seg, reason, width, height, rec, let, args):
    sts = [f["st"] for f in seg]
    feats = [rec._features(st, width, height) for st in sts]
    idx = np.linspace(0, len(feats) - 1, rec.frames).round().astype(int)
    rec.buf = [feats[i] for i in idx]
    rec.ema = None
    wprobs = rec._infer()
    order = np.argsort(-wprobs)[:5]
    w_top = [(rec.labels[int(i)], float(wprobs[int(i)])) for i in order]

    lres = let.predict_stable([let.features(f["lm"], width, height) for f in seg],
                              mode=args.letter_vote)
    if not lres:
        return "word", w_top
    if reason == "still" and lres[0][1] >= args.letter_conf:
        return "letter", lres[:5]
    w_score = -1.0 if w_top[0][0] == NULL else w_top[0][1] / max(1e-6, args.conf)
    l_score = lres[0][1] / max(1e-6, args.letter_conf)
    wv, wc = w_top[0]
    lv, lc = lres[0]
    if wv != NULL and wc >= args.conf and lc < wc + 0.03:
        return "word", w_top
    if l_score > w_score:
        return "letter", lres[:5]
    return "word", w_top
