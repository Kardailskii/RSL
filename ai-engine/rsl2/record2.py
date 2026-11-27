"""Запись персональных клипов через capture2 в схеме slovo_words_v4.

Каждое слово — N повторов. Сохраняет npz с полями:
hands (T,2,21,3), world, present, body (T,17,3), body_present,
face (T,57), face_mask, width, height, label, split="train".

Запуск:
    python -m rsl2.record2 0 --words "я,ты,еда" --reps 5
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph  # noqa: E402
import pose_tokens as pt  # noqa: E402
from rsl2.capture2 import PersonCapture  # noqa: E402

WORDS = ("я,ты,вы,да,есть,пить,еда,идти,спать,любить,хотеть,видеть,слышать,"
         "говорить,делать,хорошо,добрый,день,утро,вечер,время,друг,семья,магазин")


def draw(frame, top, bottom="", color=(240, 240, 240)):
    h, w = frame.shape[:2]
    ph.blit_text(frame, top, center=(w // 2, int(h * 0.12)), size=38, color=color)
    if bottom:
        ph.blit_text(frame, bottom, center=(w // 2, int(h * 0.22)), size=28,
                     color=(150, 220, 160))


def collect(cap, capture, seconds, word, rep, reps):
    buf = {k: [] for k in ("hands", "world", "present", "body", "body_present",
                           "face", "face_mask")}
    w = h = 0
    t0 = time.time()
    while time.time() - t0 < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        st = capture.step(frame)
        buf["hands"].append(st["hands"])
        buf["world"].append(st["world"])
        buf["present"].append(st["present"])
        buf["body"].append(st["body"])
        buf["body_present"].append(st["body_present"])
        face = st["face"]
        if face is not None:
            buf["face"].append(pt.face_features(face))
            buf["face_mask"].append(1.0)
        else:
            buf["face"].append(np.zeros(pt.FACE_FEAT_DIM, np.float32))
            buf["face_mask"].append(0.0)
        draw(frame, f"{word}  {rep + 1}/{reps}", "пишу…", (120, 235, 180))
        cv2.imshow("rsl2 record", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            return None, "quit"
        if key == ord("s"):
            return None, "skip"
    if w <= 2 or not buf["hands"]:
        return None, "empty"
    arr = {k: np.asarray(v, np.float32) for k, v in buf.items()}
    arr["width"] = np.float32(w)
    arr["height"] = np.float32(h)
    return arr, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="0")
    ap.add_argument("--words", default=WORDS)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prepare", type=float, default=1.2)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "live"))
    args = ap.parse_args()

    words = [w.strip().lower() for w in args.words.split(",") if w.strip()]
    session = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out, session)
    os.makedirs(out, exist_ok=True)
    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = ph.open_camera(src)
    capture = PersonCapture()
    saved = skipped = 0
    for word in words:
        for rep in range(args.reps):
            t0 = time.time()
            while time.time() - t0 < args.prepare:
                ok, frame = cap.read()
                if not ok:
                    break
                draw(frame, word, f"{rep + 1}/{args.reps} — приготовься",
                     (235, 220, 140))
                cv2.imshow("rsl2 record", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    return finish(cap, out, session, saved, skipped)
                if key == ord("s"):
                    break
            arr, status = collect(cap, capture, args.hold, word, rep, args.reps)
            if status == "quit":
                return finish(cap, out, session, saved, skipped)
            if status != "ok":
                skipped += 1
                continue
            arr["label"] = np.array(word)
            arr["split"] = np.array("train")
            path = os.path.join(out, f"{word}_{rep:02d}.npz")
            np.savez_compressed(path, **arr)
            saved += 1
            print(f"{word} {rep + 1}/{args.reps}: {arr['hands'].shape[0]} кадров",
                  flush=True)
    finish(cap, out, session, saved, skipped)


def finish(cap, out, session, saved, skipped):
    cap.release()
    cv2.destroyAllWindows()
    print(f"готово: {saved} клипов, пропущено {skipped}\nпапка: {out}", flush=True)
    print(f"дальше: --extra-data \"{out}\"", flush=True)


if __name__ == "__main__":
    main()
