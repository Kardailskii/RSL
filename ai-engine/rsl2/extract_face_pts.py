"""Ключевые точки лица для контактных признаков (11 точек на кадр)."""

import csv
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
CLIPS = os.path.join(ROOT, "data", "reference_words", "clips")
OUT = os.path.join(ROOT, "data", "slovo_words_face")
TASK = os.path.join(ROOT, "models", "face_landmarker.task")

# нос, глаза, рот (верх/низ/углы), подбородок, щёки, лоб
IDX = [1, 33, 263, 13, 14, 61, 291, 152, 234, 454, 10]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with open(META, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]
    os.makedirs(OUT, exist_ok=True)
    lm = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=TASK),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1, min_face_detection_confidence=0.3))
    stats = {}
    t0 = time.perf_counter()
    for i, row in enumerate(rows, 1):
        dst = os.path.join(OUT, row["id"] + ".npz")
        if os.path.exists(dst):
            stats["skip"] = stats.get("skip", 0) + 1
            continue
        src = os.path.join(CLIPS, row["label"], row["id"] + ".mp4")
        if not os.path.exists(src):
            stats["no_video"] = stats.get("no_video", 0) + 1
            continue
        cap = cv2.VideoCapture(src)
        pts, mask = [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=np.ascontiguousarray(rgb))
            res = lm.detect(img)
            h, w = frame.shape[:2]
            if res.face_landmarks:
                fl = res.face_landmarks[0]
                pts.append([[fl[k].x * w, fl[k].y * h] for k in IDX])
                mask.append(1.0)
            else:
                pts.append(np.zeros((len(IDX), 2), np.float32))
                mask.append(0.0)
        cap.release()
        if not pts:
            stats["empty"] = stats.get("empty", 0) + 1
            continue
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, pts=np.asarray(pts, np.float32),
                            mask=np.asarray(mask, np.float32),
                            label=row["label"], split=row["split"])
        os.replace(tmp, dst)
        stats["ok"] = stats.get("ok", 0) + 1
        if i % 20 == 0 or i == len(rows):
            dt = time.perf_counter() - t0
            print(f"{i}/{len(rows)} {stats} {i / dt:.2f} клип/с, "
                  f"ETA {(len(rows) - i) * dt / i / 60:.0f} мин", flush=True)
    print("готово:", stats, f"{time.perf_counter() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
