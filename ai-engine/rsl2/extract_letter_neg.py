"""Полнокадровые кисти со словесных клипов — негативы для класса «нет буквы».

Буквы учились на полнокадровом MediaPipe (bukva_to_dataset.py). Чтобы
модель букв не путала слова с буквами, ей нужны примеры «рука есть, но
это не буква». Берём клипы слов и считаем те же признаки полным кадром.

Запуск:
    python -m rsl2.extract_letter_neg --limit 400 --stride 2
"""

import argparse
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph  # noqa: E402

CLIPS = os.path.join(ROOT, "data", "reference_words", "clips")
OUT = os.path.join(ROOT, "data", "letters_neg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    paths = []
    for word in sorted(os.listdir(CLIPS)):
        folder = os.path.join(CLIPS, word)
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            if fn.endswith(".mp4"):
                paths.append(os.path.join(folder, fn))
    paths = paths[args.offset::args.stride][:args.limit]
    os.makedirs(args.out, exist_ok=True)

    done = 0
    hands_found = 0
    for path in paths:
        cap = cv2.VideoCapture(path)
        hands, mask = [], []
        w = h = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=np.ascontiguousarray(rgb))
            res = ph.hand_landmarker.detect(img)
            hp = np.zeros((2, 21, 3), np.float32)
            hm = np.zeros(2, np.float32)
            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                hp[0] = [[p.x * w, p.y * h, p.z * w] for p in lm]
                hm[0] = 1.0
            hands.append(hp)
            mask.append(hm)
        cap.release()
        if not hands:
            continue
        hands = np.stack(hands)
        mask = np.stack(mask)
        hands_found += int(mask.max(axis=1).mean() > 0.2)
        vid = os.path.splitext(os.path.basename(path))[0]
        np.savez_compressed(os.path.join(args.out, vid + ".npz"),
                            hands=hands, mask=mask,
                            width=np.float32(w), height=np.float32(h))
        done += 1
        if done % 50 == 0:
            print(f"{done}/{len(paths)}", flush=True)
    print(f"готово: {done}, с рукой: {hands_found} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
