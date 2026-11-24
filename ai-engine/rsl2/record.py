"""Протокол записи live-данных для RSL-2.

Это отдельный инструмент сбора данных, а не часть приложения: в rsl2.app
рекордера и меток нет.

Протокол по умолчанию: 33 буквы x 3 повтора, 24 слова x 5 повторов.
Сохранение — rsl2/data/live/<сессия>/<тип>/<класс>/<повтор>.npz с сырыми
лэндмарками обеих рук и тела (признаки считаются позже, офлайн).

Управление: пробел — пауза/продолжить, s — пропустить, q/Esc — выход.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np

import pose_hands as ph
from rsl2.capture import PoseCapture, stack_frames

ALPHABET = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORDS_MD = os.path.join(os.path.dirname(ROOT), "WORDS.md")


def parse_words(path=WORDS_MD):
    """Слова из WORDS.md: секции 1 и 2, строки со статусом ready."""
    words = []
    section = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("## 1."):
                section = 1
                continue
            if s.startswith("## 2."):
                section = 2
                continue
            if s.startswith("## 3."):
                section = 0
                continue
            if section == 0 or not s.startswith("|"):
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) < 3 or not cells[0].isdigit():
                continue
            if "ready" not in [c.lower() for c in cells]:
                continue
            word = cells[1]
            if word and word not in words:
                words.append(word)
    return words


def safe_name(text):
    return "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in text).strip()


def put_text(frame, text, center, size=42, color=(255, 255, 255)):
    out = ph.blit_text(frame, text, center=center, size=size, color=color)
    return frame if out is None else out


def build_plan(letters_reps, words_reps, words, order):
    items = []
    if order in ("letters", "all"):
        for rep in range(letters_reps):
            for ch in ALPHABET:
                items.append(("letter", ch, rep + 1))
    if order in ("words", "all"):
        for rep in range(words_reps):
            for word in words:
                items.append(("word", word, rep + 1))
    return items


def record_clip(cap, capture, hold_s, prompt):
    frames, stamps = [], []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < hold_s:
        ok, frame = cap.read()
        if not ok:
            continue
        stamps.append(time.perf_counter())
        frames.append(capture.step(frame))
        shown = frame.copy()
        shown = put_text(shown, prompt, (shown.shape[1] // 2, 48), size=30)
        cv2.imshow(ph.WINDOW_NAME, shown)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt
    return frames, stamps


def main(argv=None):
    ap = argparse.ArgumentParser(description="Запись live-данных RSL-2")
    ap.add_argument("--out", default=os.path.join(ROOT, "rsl2", "data", "live"))
    ap.add_argument("--session", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--source", default="0")
    ap.add_argument("--letters", type=int, default=3, help="повторов на букву")
    ap.add_argument("--words", type=int, default=5, help="повторов на слово")
    ap.add_argument("--order", choices=["letters", "words", "all"], default="all")
    ap.add_argument("--hold", type=float, default=2.0, help="секунд на жест")
    ap.add_argument("--prepare", type=float, default=1.0, help="секунд на подготовку")
    ap.add_argument("--words-file", default=WORDS_MD)
    args = ap.parse_args(argv)

    words = parse_words(args.words_file)
    if not words:
        raise SystemExit(f"не нашёл слов в {args.words_file}")
    items = build_plan(args.letters, args.words, words, args.order)
    print(f"сессия {args.session}: {len(items)} записей, слов {len(words)}")

    cap = ph.open_camera(args.source)
    capture = PoseCapture(warm=True)
    os.makedirs(os.path.join(args.out, args.session), exist_ok=True)

    meta = {"session": args.session, "source": args.source, "hold": args.hold,
            "letters_reps": args.letters, "words_reps": args.words, "words": words,
            "clips": []}
    paused = False
    idx = 0
    try:
        while idx < len(items):
            kind, name, rep = items[idx]
            if paused:
                ok, frame = cap.read()
                if ok:
                    shown = put_text(frame, "ПАУЗА  (пробел — дальше)", (frame.shape[1] // 2, 60), 34)
                    cv2.imshow(ph.WINDOW_NAME, shown)
                key = cv2.waitKey(30) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), 27):
                    break
                continue

            label = f"{name}  ({idx + 1}/{len(items)}, повтор {rep})"
            t_end = time.perf_counter() + args.prepare
            while time.perf_counter() < t_end:
                ok, frame = cap.read()
                if not ok:
                    continue
                shown = put_text(frame, f"Приготовься: {label}",
                                 (frame.shape[1] // 2, 60), 32, (120, 220, 255))
                cv2.imshow(ph.WINDOW_NAME, shown)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    raise KeyboardInterrupt
                if key == ord(" "):
                    paused = True
                    break
                if key == ord("s"):
                    idx += 1
                    break
            else:
                frames, stamps = record_clip(cap, capture, args.hold, label)
                if not frames:
                    print("  пустой клип, пропуск")
                    idx += 1
                    capture.reset()
                    continue
                fps = (len(stamps) - 1) / max(stamps[-1] - stamps[0], 1e-6) if len(stamps) > 1 else 0.0
                folder = os.path.join(args.out, args.session, kind, safe_name(name))
                os.makedirs(folder, exist_ok=True)
                path = os.path.join(folder, f"{rep:02d}.npz")
                data = stack_frames(frames)
                data.update({"fps": np.float32(fps), "kind": np.str_(kind),
                             "name": np.str_(name), "rep": np.int32(rep)})
                np.savez_compressed(path, **data)
                meta["clips"].append({"kind": kind, "name": name, "rep": rep,
                                      "path": os.path.relpath(path, args.out),
                                      "frames": len(frames), "fps": round(fps, 2)})
                print(f"  {label}: {len(frames)} кадров, {fps:.1f} fps")
                idx += 1
                capture.reset()
            if paused:
                continue
    except KeyboardInterrupt:
        print("остановлено пользователем")
    finally:
        with open(os.path.join(args.out, args.session, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        cap.release()
        cv2.destroyAllWindows()
    print(f"готово: {len(meta['clips'])} клипов -> {os.path.join(args.out, args.session)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
