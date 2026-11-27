"""Переэкстракция Bukva с ДВУМЯ руками.

Старая конвертация сохраняла только первую кисть (`hand_landmarks[0]`),
поэтому вторая рука в буквенных данных отсутствовала. Здесь те же видео
прогоняются через HandLandmarker с num_hands=2, а кисти раскладываются по
слотам LEFT(0) / RIGHT(1) согласно handedness MediaPipe.

Вход:  data/bukva_dactyl/metadata.csv (список клипов и меток)
Видео: data/bukva/trimmed/<attachment_id>.mp4
Выход: data/bukva_dactyl_2h/<attachment_id>.npz  (hands (T,2,21,3), mask (T,2))

Resume: готовые npz пропускаются. Старый каталог не изменяется.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "bukva_dactyl")
VIDEOS = os.path.join(ROOT, "data", "bukva", "trimmed")
OUT = os.path.join(ROOT, "data", "bukva_dactyl_2h")
TASK = os.path.join(ROOT, "models", "hand_landmarker.task")
MP_CONF = 0.30

_lm = None
_swap = False
_mp = None


def _init(task_path, swap):
    global _lm, _swap, _mp
    _swap = bool(swap)
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
    _lm = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=task_path),
        num_hands=2,
        min_hand_detection_confidence=MP_CONF,
    ))
    _mp = mp


def _slots(res, w, h):
    hp = np.zeros((2, 21, 3), np.float32)
    hm = np.zeros(2, np.float32)
    for i, lms in enumerate(res.hand_landmarks[:2]):
        side = ""
        if res.handedness and i < len(res.handedness) and res.handedness[i]:
            side = (res.handedness[i][0].display_name or "").upper()
        if _swap:
            side = {"LEFT": "RIGHT", "RIGHT": "LEFT"}.get(side, side)
        slot = 0 if side == "LEFT" else 1 if side == "RIGHT" else -1
        if slot < 0 or hm[slot] > 0:
            free = [s for s in (0, 1) if hm[s] == 0]
            if not free:
                continue
            slot = free[0]
        hp[slot] = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], np.float32)
        hm[slot] = 1.0
    return hp, hm


def _process(job):
    aid, videos, out = job
    path = os.path.join(out, aid + ".npz")
    if os.path.exists(path):
        return "skip"
    video = os.path.join(videos, aid + ".mp4")
    if not os.path.exists(video):
        return "no_video"
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return "no_video"
    hands, masks = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = _lm.detect(img)
        hp, hm = _slots(res, w, h)
        hands.append(hp)
        masks.append(hm)
    cap.release()
    if not hands:
        return "empty"
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, hands=np.stack(hands).astype(np.float32),
                        mask=np.stack(masks).astype(np.float32))
    os.replace(tmp, path)
    return "ok"


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_metadata(rows, out):
    rows = [r for r in rows if os.path.exists(os.path.join(out, r["attachment_id"] + ".npz"))]
    if not rows:
        return 0
    fields = list(rows[0].keys())
    for r in rows:
        r["path"] = os.path.join("data", "bukva_dactyl_2h", r["attachment_id"] + ".npz")
    with open(os.path.join(out, "metadata.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bukva: две руки")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--videos", default=VIDEOS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--swap", action="store_true", help="поменять слоты LEFT/RIGHT")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    rows = read_rows(os.path.join(args.src, "metadata.csv"))
    if args.limit:
        rows = rows[:args.limit]
    jobs = [(r["attachment_id"], args.videos, args.out) for r in rows]
    print(f"клипов: {len(jobs)}, воркеров: {args.workers}, swap={args.swap}")

    stats = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.task, args.swap)) as ex:
        for i, status in enumerate(ex.map(_process, jobs, chunksize=2), 1):
            stats[status] = stats.get(status, 0) + 1
            if i % 200 == 0:
                print(f"{i}/{len(jobs)}  {stats}  {time.time() - t0:.0f} c", flush=True)

    n = write_metadata(rows, args.out)
    for name in ("labels.json", "splits.json"):
        src = os.path.join(args.src, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out, name))

    present = np.zeros(2)
    files = [r["attachment_id"] for r in rows
             if os.path.exists(os.path.join(args.out, r["attachment_id"] + ".npz"))][:200]
    for aid in files:
        z = np.load(os.path.join(args.out, aid + ".npz"))
        present += z["mask"].mean(axis=0)
    if len(files):
        present /= len(files)
    print(f"готово: {stats}, metadata {n}, время {time.time() - t0:.0f} c")
    print(f"средняя доля кадров с рукой: LEFT {present[0]:.3f} / RIGHT {present[1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
