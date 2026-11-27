"""Переизвлечение 24 слов в формате v4: image-z, world-z, мимика.

Источник — 480 эталонных mp4 (по 20 на слово), id совпадают с
data/slovo_words_full/metadata.csv. Пишет data/slovo_words_v4/<id>.npz:
  hands (T,2,21,3) image, world (T,2,21,3) метры, present (T,2),
  body (T,17,3), body_present (T,), face (T,57), face_mask (T,), label/user_id/split.
"""

import csv
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rsl2.capture2 import PersonCapture  # noqa: E402
import pose_tokens as pt  # noqa: E402

META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
CLIPS = os.path.join(ROOT, "data", "reference_words", "clips")
OUT = os.path.join(ROOT, "data", "slovo_words_v4")


def process(row, cap2, out_dir):
    vid = row["id"]
    dst = os.path.join(out_dir, vid + ".npz")
    if os.path.exists(dst):
        return "skip"
    src = os.path.join(CLIPS, row["label"], vid + ".mp4")
    if not os.path.exists(src):
        return "no_video"
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return "no_open"
    hands, world, present, body, body_present, faces, face_mask = [], [], [], [], [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        d = cap2.step(frame)
        hands.append(d["hands"])
        world.append(d["world"])
        present.append(d["present"])
        body.append(d["body"])
        body_present.append(d["body_present"])
        if d["face"] is not None:
            faces.append(pt.face_features(d["face"]))
            face_mask.append(1.0)
        else:
            faces.append(np.zeros(pt.FACE_FEAT_DIM, np.float32))
            face_mask.append(0.0)
    cap.release()
    if not hands:
        return "empty"
    tmp = dst + ".tmp.npz"
    np.savez_compressed(tmp,
                        hands=np.stack(hands).astype(np.float32),
                        world=np.stack(world).astype(np.float32),
                        present=np.stack(present).astype(np.float32),
                        body=np.stack(body).astype(np.float32),
                        body_present=np.array(body_present, np.float32),
                        face=np.stack(faces).astype(np.float32),
                        face_mask=np.array(face_mask, np.float32),
                        label=row["label"], user_id=row["user_id"],
                        split=row["split"], T=len(hands))
    os.replace(tmp, dst)
    return "ok"


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with open(META, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]
    os.makedirs(OUT, exist_ok=True)
    cap2 = PersonCapture()
    stats = {}
    t0 = time.perf_counter()
    for i, row in enumerate(rows, 1):
        st = process(row, cap2, OUT)
        stats[st] = stats.get(st, 0) + 1
        if i % 20 == 0 or i == len(rows):
            dt = time.perf_counter() - t0
            eta = dt / i * (len(rows) - i)
            print(f"{i}/{len(rows)} {stats} {i / dt:.2f} клип/с, ETA {eta / 60:.0f} мин",
                  flush=True)
    print("готово:", stats, f"{time.perf_counter() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
