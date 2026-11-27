"""Единый поток RSL-2: сегментация жеста → слово или буква.

Запуск:
    python -m rsl2.live2 0
    python -m rsl2.live2 path/to/video.mp4 --no-preview

Клавиши: q / Esc — выход, c — очистить.
"""

from __future__ import annotations

import argparse
import time

import cv2
import mediapipe as mp
import numpy as np

import pose_hands as ph
from rsl2.capture2 import PersonCapture
from rsl2.letter_live import LetterLive
from rsl2.word_live import WordLive

NULL = "нет жеста"


def frame_hand(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = ph.hand_landmarker.detect(img)
    if not res.hand_landmarks:
        return None
    h, w = frame.shape[:2]
    lm = res.hand_landmarks[0]
    return np.array([[p.x * w, p.y * h, p.z * w] for p in lm], np.float32)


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


def draw(frame, phrase, last, conf, kind, fps, top5=()):
    h, w = frame.shape[:2]
    ph.blit_text(frame, phrase or "…", center=(w // 2, int(h * 0.12)),
                 size=34, color=(240, 240, 240))
    if last:
        color = (120, 235, 180) if kind == "word" else (255, 210, 120)
        ph.blit_text(frame, f"{last}  {conf:.2f}  [{kind}]",
                     center=(w // 2, int(h * 0.20)), size=30, color=color)
    if top5:
        ph.blit_text(frame, "  ".join(f"{a}:{b:.2f}" for a, b in top5[:3]),
                     center=(w // 2, int(h * 0.26)), size=20, color=(200, 200, 200))
    ph.blit_text(frame, f"{fps:.1f} fps", center=(80, 30), size=20, color=(180, 180, 180))


def main(argv=None):
    ap = argparse.ArgumentParser(description="RSL-2: буквы и слова одним потоком")
    ap.add_argument("source", default="0", help="0/1 — камера, иначе видеофайл")
    ap.add_argument("--conf", type=float, default=0.50, help="порог слова")
    ap.add_argument("--letter-conf", type=float, default=0.40, help="порог буквы")
    ap.add_argument("--letter-vote", default="avg",
                    choices=("majority", "avg", "best"),
                    help="агрегация окон буквы")
    ap.add_argument("--motion", type=float, default=0.06,
                    help="ниже этого разброса запястья — буква, выше — слово")
    ap.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--window", type=int, default=0, help="окно слов (0 = из чекпоинта)")
    ap.add_argument("--model", default="models/rsl2_words_a45.pt")
    ap.add_argument("--letters", default="models/rsl2_letters3.pt")
    ap.add_argument("--pause", type=float, default=0.6)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    cap = ph.open_camera(args.source)
    if not cap.isOpened():
        print(f"не открылся источник: {args.source}")
        return 1
    capture = PersonCapture()
    rec = WordLive(model_path=args.model, window=args.window)
    let = LetterLive(model_path=args.letters)
    segm = Segmenter()

    words = []
    letters = ""
    last, last_conf, last_kind, top5 = "", 0.0, "", ()
    pause_until = 0.0
    t_prev = time.perf_counter()
    fps = 0.0

    def phrase():
        parts = list(words)
        if letters:
            parts.append(letters)
        s = " ".join(parts)
        return s[0].upper() + s[1:] if s else ""

    def handle(seg):
        nonlocal last, last_conf, last_kind, top5, pause_until, words, letters
        if not seg:
            return
        seg, reason = seg
        kind, top = classify(seg, reason, w, h, rec, let, args)
        if not top:
            return
        label, conf = top[0]
        thr = args.conf if kind == "word" else args.letter_conf
        now = time.perf_counter()
        if label == NULL or conf < thr or now < pause_until:
            if args.debug:
                print(f"[{kind}] отказ {label} {conf:.2f}", flush=True)
            return
        if kind == "word":
            if letters:
                words.append(letters)
                letters = ""
            if not words or words[-1].lower() != label.lower():
                words = (words + [label])[-12:]
        elif len(letters) < 24:
            letters += label
        last, last_conf, last_kind, top5 = label, conf, kind, top
        pause_until = now + args.pause
        if args.debug:
            print(f"[{kind}] {label} {conf:.2f} "
                  + " ".join(f"{a}:{b:.2f}" for a, b in top[:5]), flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            handle(segm.flush())
            break
        st = capture.step(frame)
        h, w = frame.shape[:2]
        lm = frame_hand(frame)
        has_hand = lm is not None or bool(np.any(st["present"] > 0.5))
        handle(segm.push(st, lm, has_hand, w, h))
        now = time.perf_counter()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
        if args.preview:
            draw(frame, phrase(), last, last_conf, last_kind, fps, top5)
            cv2.imshow("RSL-2 unified", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                words, letters = [], ""
                last, last_conf, last_kind, top5 = "", 0.0, "", ()
                pause_until = 0.0
    cap.release()
    if args.preview:
        cv2.destroyAllWindows()
    print("фраза:", phrase() or "—")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
