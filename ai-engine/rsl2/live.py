"""Live-демо RSL-2: person-locked захват + 24 слова unified_pose.

Запуск:
    python -m rsl2.live 0
    python -m rsl2.live path/to/video.mp4 --no-preview

Клавиши: q / Esc — выход, c — очистить фразу.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

import pose_hands as ph
from rsl2 import sentence
from rsl2.capture2 import PersonCapture
from word_infer import UnifiedWordRecognizer


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RSL-2 live: 24 слова")
    ap.add_argument("source", default="0", help="0/1 — камера, иначе видеофайл")
    ap.add_argument("--conf", type=float, default=0.50, help="порог слова")
    ap.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--window", type=int, default=96, help="окно unified (кадров)")
    return ap.parse_args(argv)


def draw(frame, phrase, last_word, conf, fps, top5=()):
    h, w = frame.shape[:2]
    ph.blit_text(frame, phrase or "…",
                 center=(w // 2, int(h * 0.12)), size=34, color=(240, 240, 240))
    if last_word:
        ph.blit_text(frame, f"{last_word}  {conf:.2f}",
                     center=(w // 2, int(h * 0.20)), size=30, color=(120, 235, 180))
    if top5:
        ph.blit_text(frame, "  ".join(f"{w_}:{p:.2f}" for w_, p in top5[:3]),
                     center=(w // 2, int(h * 0.26)), size=20, color=(200, 200, 200))
    ph.blit_text(frame, f"{fps:.1f} fps", center=(80, 30), size=20, color=(180, 180, 180))


def main(argv=None):
    args = parse_args(argv)
    cap = ph.open_camera(args.source)
    if not cap.isOpened():
        print(f"не открылся источник: {args.source}")
        return 1
    capture = PersonCapture()
    rec = UnifiedWordRecognizer(window=args.window, conf_threshold=args.conf)
    tokens = []
    last_word, last_conf, top5 = "", 0.0, ()
    t_prev = time.perf_counter()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        st = capture.step(frame)
        body = st["body"] if st["body_present"] > 0.5 else None
        hands = [{"kpts": st["hands"][i]} for i in range(2) if st["present"][i] > 0.5]
        res = rec.update(hands, body=body, face=st["face"],
                         width=frame.shape[1], height=frame.shape[0])
        if res:
            tokens = sentence.add(tokens, res["word"])
            last_word, last_conf = res["word"], float(res.get("conf", 0.0))
            top5 = tuple(res.get("top5") or ())
        now = time.perf_counter()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
        if args.preview:
            draw(frame, sentence.text(tokens), last_word, last_conf, fps, top5)
            cv2.imshow("RSL-2 live", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                tokens, last_word, last_conf, top5 = [], "", 0.0, ()
                rec.reset()
    cap.release()
    if args.preview:
        cv2.destroyAllWindows()
    print("фраза:", sentence.text(tokens) or "—")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
