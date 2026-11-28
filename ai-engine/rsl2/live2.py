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
import numpy as np

from rsl2 import hand_ff, llm, sentence
from rsl2.segment import NULL, Segmenter, classify
from rsl2.video import blit_text, draw_skeleton, open_camera

from rsl2.capture2 import PersonCapture
from rsl2.letter_live import LetterLive
from rsl2.word_live import WordLive

NULL = "нет жеста"
AMBIG = {"Ш": "ш(щ)", "Щ": "ш(щ)", "Ш/Щ": "ш(щ)"}  # в данных неразличимы — один неоднозначный токен
TWIN = {"Й": "И", "Щ": "Ш", "Ъ": "Ь", "Ь": "Ъ"}  # статичный «двойник» динамической буквы


def draw(frame, phrase, last, conf, kind, fps, top5=(), llm_text="", llm_busy=False):
    h, w = frame.shape[:2]
    blit_text(frame, phrase or "…", center=(w // 2, int(h * 0.10)),
                 size=34, color=(240, 240, 240))
    if llm_text or llm_busy:
        blit_text(frame, llm_text or "перевод…",
                     center=(w // 2, int(h * 0.16)), size=26, color=(150, 225, 255))
    if last:
        color = (120, 235, 180) if kind == "word" else (255, 210, 120)
        blit_text(frame, f"{last}  {conf:.2f}  [{kind}]",
                     center=(w // 2, int(h * 0.23)), size=30, color=color)
    if top5:
        blit_text(frame, "  ".join(f"{a}:{b:.2f}" for a, b in top5[:3]),
                     center=(w // 2, int(h * 0.29)), size=20, color=(200, 200, 200))
    blit_text(frame, f"{fps:.1f} fps", center=(80, 30), size=20, color=(180, 180, 180))


def main(argv=None):
    ap = argparse.ArgumentParser(description="RSL-2: буквы и слова одним потоком")
    ap.add_argument("source", default="0", help="0/1 — камера, иначе видеофайл")
    ap.add_argument("--conf", type=float, default=0.55, help="порог слова")
    ap.add_argument("--letter-conf", type=float, default=0.35, help="порог буквы")
    ap.add_argument("--letter-gate", action=argparse.BooleanOptionalAction, default=False,
                    help="отсекать буквы моделью с классом «нет буквы»")
    ap.add_argument("--letter-pair", default="models/rsl2_letters4.pt",
                    help="модель со слитым классом Ш/Щ")
    ap.add_argument("--letter-vote", default="avg",
                    choices=("majority", "avg", "best"),
                    help="агрегация окон буквы")
    ap.add_argument("--motion", type=float, default=0.06,
                    help="ниже этого разброса запястья — буква, выше — слово")
    ap.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--window", type=int, default=0, help="окно слов (0 = из чекпоинта)")
    ap.add_argument("--model", default="models/rsl2_words_a45.pt")
    ap.add_argument("--letters", default="models/rsl2_letters.pt")
    ap.add_argument("--pause", type=float, default=0.6)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--skeleton", action=argparse.BooleanOptionalAction, default=False,
                    help="рисовать скелет кистей/тела (отладка); клавиша b")
    ap.add_argument("--llm", action=argparse.BooleanOptionalAction, default=False,
                    help="переводить фразы через локальную Ollama")
    ap.add_argument("--llm-model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--llm-url", default=llm.DEFAULT_URL)
    ap.add_argument("--llm-delay", type=float, default=0.8)
    args = ap.parse_args(argv)

    cap = open_camera(args.source)
    if not cap.isOpened():
        print(f"не открылся источник: {args.source}")
        return 1
    capture = PersonCapture()
    rec = WordLive(model_path=args.model, window=args.window)
    let = LetterLive(model_path=args.letters)
    gate = LetterLive(model_path="models/rsl2_letters3.pt") if args.letter_gate else None
    pair = LetterLive(model_path=args.letter_pair) if args.letter_pair else None
    segm = Segmenter()
    translator = None
    if args.llm:
        if llm.available(url=args.llm_url):
            print("LLM: прогрев модели…", flush=True)
            llm.warmup(model=args.llm_model, url=args.llm_url)
            translator = llm.Worker(model=args.llm_model, url=args.llm_url)
        else:
            print("LLM: Ollama недоступна — работаю на правилах", flush=True)
    llm_text = ""
    llm_due = 0.0
    last_gloss = ""
    t_start = time.perf_counter()

    stream = []
    last, last_raw, last_conf, last_kind, top5 = "", "", 0.0, "", ()
    last_time = 0.0
    pause_until = 0.0
    pend = ["", 0, 0.0]
    t_prev = time.perf_counter()
    fps = 0.0
    show_skel = bool(args.skeleton)

    def phrase():
        s = sentence.phrase_text(stream)
        return s[0].upper() + s[1:] if s else ""

    def gloss_items():
        return sentence.clean_stream(stream)

    def gloss_tokens():
        return [text for _kind, text in gloss_items()]

    def handle(seg):
        nonlocal last, last_raw, last_conf, last_kind, top5, pause_until, stream, last_time, llm_due, pend
        if not seg:
            return
        seg, reason = seg
        kind, top = classify(seg, reason, w, h, rec, let, args, gate=gate, pair=pair)
        if not top:
            return
        label, conf = top[0]
        thr = args.conf if kind == "word" else args.letter_conf
        now = time.perf_counter()
        if label == NULL or conf < thr:
            if args.debug:
                print(f"[{kind}] отказ {label} {conf:.2f}", flush=True)
            return
        switching = kind == "letter" and label != last_raw
        if kind == "letter":
            if now - t_start < 1.2:
                if args.debug:
                    print(f"[letter] {label}: прогрев камеры, пропуск", flush=True)
                return
            if label == pend[0] and now - pend[2] < 1.5:
                if now - pend[2] >= 0.18:
                    pend[1] += 1
            else:
                pend = [label, 1, now]
            pend[2] = now
            if pend[1] < 3:
                if args.debug:
                    print(f"[letter] {label}: подтверждение {pend[1]}/3", flush=True)
                return
        else:
            pend = ["", 0, 0.0]
        if now < pause_until and not switching:
            if args.debug:
                print(f"[{kind}] пауза {label} {conf:.2f}", flush=True)
            return
        if kind == "letter":
            if last_kind == "letter" and now - last_time > 2.0:
                stream = (stream + [("sep", "")])[-24:]
            if label == last_raw and now - last_time < 2.0:
                if args.debug:
                    print(f"[letter] повтор {label} — пропуск", flush=True)
                return
            if TWIN.get(last_raw) == label and now - last_time < 1.5:
                if args.debug:
                    print(f"[letter] {label} — двойник {last_raw}, пропуск", flush=True)
                return
        if kind == "word":
            if not stream or stream[-1][0] != "word" or stream[-1][1].lower() != label.lower():
                stream = (stream + [("word", label)])[-24:]
        else:
            run = 0
            for k, _t in reversed(stream):
                if k != "letter":
                    break
                run += 1
            if run < 24:
                stream = (stream + [("letter", AMBIG.get(label, label))])[-24:]
        last, last_raw, last_conf, last_kind, top5 = label, label, conf, kind, top
        last_time = now
        pause_until = now + (0.25 if kind == "letter" else args.pause)
        llm_due = now + args.llm_delay
        if args.debug:
            print(f"[{kind}] {label} {conf:.2f} t={now - t_start:.2f}s "
                  + " ".join(f"{a}:{b:.2f}" for a, b in top[:5]), flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            handle(segm.flush())
            break
        st = capture.step(frame)
        h, w = frame.shape[:2]
        lm = hand_ff.detect(frame)
        has_hand = lm is not None or bool(np.any(st["present"] > 0.5))
        seg = segm.push(st, lm, has_hand, w, h)
        if seg:
            handle(seg)
        elif segm.still >= 4 and len(segm.frames) >= 8:
            part = segm.frames[-24:]
            kind, top = classify(part, "still", w, h, rec, let, args, gate=gate, pair=pair)
            if kind == "letter" and top:
                handle((part, "still"))
        now = time.perf_counter()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
        if translator is not None:
            items = gloss_items()
            cur = llm.render(items) if items else ""
            got = translator.poll()
            if got is not None:
                key, text = got
                if text and key == cur:
                    llm_text = text
            if cur and cur != last_gloss:
                last_gloss = cur
                llm_due = now + args.llm_delay
            elif cur and llm_due and now >= llm_due:
                llm_due = 0.0
                translator.submit(items)
        if args.preview:
            if show_skel:
                draw_skeleton(frame, st, lm)
            draw(frame, phrase(), last, last_conf, last_kind, fps, top5,
                 llm_text=llm_text, llm_busy=bool(translator and translator.busy))
            cv2.imshow("RSL-2 unified", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("b"):
                show_skel = not show_skel
            if key == ord("c"):
                stream = []
                last, last_raw, last_conf, last_kind, top5 = "", "", 0.0, "", ()
                pause_until = 0.0
                last_time = 0.0
                llm_text = ""
                last_gloss = ""
                llm_due = 0.0
    cap.release()
    if args.preview:
        cv2.destroyAllWindows()
    print("фраза:", phrase() or "—")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
