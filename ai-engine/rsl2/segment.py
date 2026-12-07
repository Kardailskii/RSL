"""Сегментация жеста и выбор «буква или слово» — без тяжёлых зависимостей."""

from __future__ import annotations

import numpy as np

from rsl2 import motion_type

NULL = "нет жеста"

# Буквы, которые в дактиле показываются с движением: статичная поза их не различает.
DYNAMIC_LETTERS = {"Д", "Ё", "З", "Й", "К", "Щ", "Ъ", "Ь"}


class Segmenter:
    def __init__(self, min_len=6, end_pause=6, max_len=120, still_after=5,
                 still_min_len=20):
        self.min_len = int(min_len)
        self.end_pause = int(end_pause)
        self.max_len = int(max_len)
        self.still_after = int(still_after)
        # статичную позу держим до этого числа кадров: на 7 кадрах буквы путаются
        self.still_min_len = int(still_min_len)
        self.frames = []
        self.idle = 0
        self.still = 0
        self.reason = ""

    def push(self, st, lm, has_hand, w, h):
        if has_hand:
            self.frames.append({"st": st, "lm": lm})
            self.idle = 0
            self.still = self.still + 1 if self._still(w, h) else 0
            if self.still >= self.still_after and len(self.frames) >= self.still_min_len:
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
        seg = self.frames[-8:]
        pts = []
        for f in seg:
            lm = f.get("lm")
            if lm is not None:
                pts.append((float(lm[0][0]) / w, float(lm[0][1]) / h))
                continue
            st = f["st"]
            for s in range(2):
                if st["present"][s] > 0.5:
                    pts.append((float(st["hands"][s][0][0]) / w,
                                float(st["hands"][s][0][1]) / h))
                    break
        if len(pts) < 3:
            return False
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return max(max(xs) - min(xs), max(ys) - min(ys)) < 0.022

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


def _hand_motion(feats):
    pts = [(f[0][0][42], f[0][0][43]) for f in feats if f[1][0] > 0.5]
    if len(pts) < 2:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def _hand_path(feats):
    """Сумма перемещений запястья — буква почти не двигается, слово проходит путь."""
    total = 0.0
    for side in range(2):
        pts = [(f[0][side][42], f[0][side][43]) for f in feats if f[1][side] > 0.5]
        for a, b in zip(pts, pts[1:]):
            total += float(np.hypot(b[0] - a[0], b[1] - a[1]))
    return total


def _near_face(feats, thr=0.45):
    """Рука у лица/шеи — это жест-слово (слышать, слушать, говорить, пить), не буква."""
    for hf, hm, bf, bm, _ff, _fm in feats:
        if bm < 0.5:
            continue
        nose = np.array([bf[0], bf[1]], np.float32)
        span = float(np.linalg.norm(bf[10:12] - bf[12:14]))
        if span < 1e-3:
            continue
        for s in range(2):
            if hm[s] > 0.5:
                wrist = np.array([hf[s][42], hf[s][43]], np.float32)
                if float(np.linalg.norm(wrist - nose)) / span < thr:
                    return True
    return False


def _hand_quality(seg):
    """Максимум P(рука) по кадрам сегмента: у лица стабильно низкий, у руки есть высокие."""
    vals = []
    for f in seg:
        st = f["st"]
        ver = st.get("ver")
        present = st.get("present")
        if ver is None or present is None:
            return None
        for s in range(2):
            if present[s] > 0.5:
                vals.append(float(ver[s]))
    return max(vals) if vals else 0.0


def classify(seg, reason, width, height, rec, let, args, gate=None, pair=None,
             letter_priority=False, motion_models=None):
    sts = [f["st"] for f in seg]
    feats = [rec._features(st, width, height) for st in sts]
    hand_cov = float(np.mean([f.get("lm") is not None for f in seg]))
    if hand_cov < 0.5:
        return "none", []
    quality = _hand_quality(seg)
    if quality is not None and quality < 0.12:
        return "none", []
    idx = np.linspace(0, len(feats) - 1, rec.frames).round().astype(int)
    rec.buf = [feats[i] for i in idx]
    rec.ema = None
    wprobs = rec._infer()
    order = np.argsort(-wprobs)[:5]
    w_top = [(rec.labels[int(i)], float(wprobs[int(i)])) for i in order]

    lseq = [let.features(f["lm"], width, height) for f in seg]
    lres = let.predict_stable(lseq, mode=args.letter_vote)
    full = getattr(let, "predict_full", None)
    if full is not None:
        lf = full(lseq)
        if lf and (not lres or lf[0][1] > lres[0][1] + 0.05):
            lres = lf
    if gate is not None and lres:
        gseq = [gate.features(f["lm"], width, height) for f in seg if f["lm"] is not None]
        g = gate.predict_raw(gseq) if gseq else []
        if g and g[0][0] == "нет буквы" and g[0][1] >= 0.5:
            lres = []

    near = _near_face(feats)
    static = _hand_path(feats) < 0.06
    wv, wc = w_top[0]
    w_ok = wv != NULL and wc >= args.conf and len(feats) >= 12
    margin = lres[0][1] - (lres[1][1] if len(lres) > 1 else 0.0) if lres else 0.0
    l_ok = bool(lres) and lres[0][1] >= args.letter_conf and margin >= 0.12

    if pair is not None and not near and 6 <= len(feats) <= 48:
        base_top = lres[0][0] if lres else ""
        pair_sum = sum(p for lab, p in lres[:2] if lab in ("Ш", "Щ"))
        if base_top in ("Ш", "Щ", "Ц") or pair_sum >= 0.55:
            pseq = [pair.features(f["lm"], width, height) for f in seg if f["lm"] is not None]
            pr = pair.predict_raw(pseq) if pseq else []
            if pr and pr[0][0] == "Ш/Щ" and pr[0][1] >= 0.75:
                return "letter", [pr[0]]

    if getattr(args, "debug", False):
        print(f"[cls] n={len(feats)} static={static} near={near} wc={wc:.2f} "
              f"l={lres[:2]} l_ok={l_ok}", flush=True)

    if near:
        return "word", w_top
    resolved = motion_type.resolve(lres, w_top, feats, models=motion_models)
    if resolved is not None:
        return resolved
    # без движения «З» неотличима от слова: оставляем слово
    if (lres and lres[0][0] == "З" and not letter_priority
            and w_top and w_top[0][0] != NULL):
        return "word", w_top
    if l_ok and len(feats) >= 6 and len(feats) <= 48:
        # в режиме дактиля динамическая буква важнее похожего слова (З vs «ты»)
        if letter_priority and lres[0][0] in DYNAMIC_LETTERS:
            return "letter", lres[:5]
        if static and (not w_ok or lres[0][1] >= wc - 0.05):
            return "letter", lres[:5]
        if reason == "still" and lres[0][1] >= wc + 0.20:
            return "letter", lres[:5]
        # динамические буквы (Д, Ё, З, Й, К, Щ, Ъ, Ь) — с движением, статики не будет
        if lres[0][0] in DYNAMIC_LETTERS and (not w_ok or lres[0][1] >= wc + 0.10):
            return "letter", lres[:5]
    if w_ok:
        return "word", w_top
    return "word", w_top
