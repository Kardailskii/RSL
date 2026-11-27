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
from rsl2.word_live import WordLive


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RSL-2 live: 24 слова")
    ap.add_argument("source", default="0", help="0/1 — камера, иначе видеофайл")
    ap.add_argument("--conf", type=float, default=0.50, help="порог слова")
    ap.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--window", type=int, default=0,
                    help="окно модели (0 = взять из чекпоинта)")
    ap.add_argument("--model", default="models/rsl2_words_a44s.pt",
                    help="чекпоинт слов (v4, capture2)")
    ap.add_argument("--pause", type=float, default=1.2,
                    help="пауза после слова, сек (блокирует следующие слова)")
    ap.add_argument("--debug", action="store_true", help="печатать распознавания")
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
    rec = WordLive(model_path=args.model, window=args.window, conf_threshold=args.conf,
                   stride=2, stable=2, pad="end")
    tokens = []
    last_word, last_conf, top5 = "", 0.0, ()
    pause_until = 0.0
    t_prev = time.perf_counter()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        st = capture.step(frame)
        res = rec.update_frame(st, frame.shape[1], frame.shape[0])
        if res:
            now_emit = time.perf_counter()
            if now_emit >= pause_until:
                tokens = sentence.add(tokens, res["word"])
                last_word, last_conf = res["word"], float(res.get("conf", 0.0))
                top5 = tuple(res.get("top5") or ())
                pause_until = now_emit + args.pause
                if args.debug:
                    print(f"[word] {last_word} {last_conf:.2f} "
                          + " ".join(f"{w_}:{p:.2f}" for w_, p in top5[:5]), flush=True)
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
                pause_until = 0.0
                rec.reset()
    cap.release()
    if args.preview:
        cv2.destroyAllWindows()
    print("фраза:", sentence.text(tokens) or "—")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
