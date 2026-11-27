# -*- coding: utf-8 -*-
"""Кропы кисти по кадрам клипов Bukva — вход для буквенной CNN.

Лэндмарки уже есть в npz (hands (T,2,21,3), mask (T,2)), поэтому MediaPipe
не нужен: берём 10 равномерных кадров, режем квадрат вокруг кисти.

Результат: data/letter_crops/<attachment_id>.npz
  crops (N,112,112,3) uint8, label, user_id, t (индексы кадров)

Запуск: python tools/build_letter_crops.py [--workers 6] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "bukva_dactyl")
VIDEOS = os.path.join(ROOT, "data", "bukva", "trimmed")
OUT = os.path.join(ROOT, "data", "letter_crops")


def crop_square(frame, box, size, margin=0.25):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    side = max(side, 16)
    a = int(round(cx - side / 2))
    b = int(round(cy - side / 2))
    c = int(round(cx + side / 2))
    d = int(round(cy + side / 2))
    a, b = max(0, a), max(0, b)
    c, d = min(w, c), min(h, d)
    if c - a < 8 or d - b < 8:
        return None
    return cv2.resize(frame[b:d, a:c], (size, size), interpolation=cv2.INTER_AREA)


def hand_box(hands_t, mask_t):
    """Бокс кисти по слотам с mask>0.5; None, если рук нет."""
    best, area = None, 0.0
    for slot in range(hands_t.shape[0]):
        if mask_t[slot] <= 0.5:
            continue
        xy = hands_t[slot, :, :2]
        x0, y0 = xy[:, 0].min(), xy[:, 1].min()
        x1, y1 = xy[:, 0].max(), xy[:, 1].max()
        a = (x1 - x0) * (y1 - y0)
        if a > area:
            best, area = (x0, y0, x1, y1), a
    return best


def process(row, size, n_frames):
    dst = os.path.join(OUT, row["attachment_id"] + ".npz")
    if os.path.exists(dst):
        return "skip"
    npz = os.path.join(ROOT, row["path"])
    if not os.path.exists(npz):
        return "no_npz"
    z = np.load(npz)
    hands, mask = z["hands"], z["mask"]
    cap = cv2.VideoCapture(os.path.join(VIDEOS, row["attachment_id"] + ".mp4"))
    if not cap.isOpened():
        return "no_video"
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(hands)
    total = min(total, len(hands))
    if total < 4:
        cap.release()
        return "short"
    idxs = np.linspace(0, total - 1, min(n_frames, total)).round().astype(int)
    crops, used = [], []
    for t in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, frame = cap.read()
        if not ok:
            continue
        box = hand_box(hands[t], mask[t])
        if box is None:
            continue
        c = crop_square(frame, box, size)
        if c is None:
            continue
        crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        used.append(int(t))
    cap.release()
    if not crops:
        return "empty"
    tmp = dst + ".part.npz"
    np.savez_compressed(tmp, crops=np.stack(crops), label=row["label"],
                        user_id=row["user_id"], t=np.array(used, np.int32))
    os.replace(tmp, dst)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(DATA, "metadata.csv"),
                                    encoding="utf-8")))
    if args.limit:
        rows = rows[:args.limit]
    print(f"клипов: {len(rows)} | кадров на клип: {args.frames} | "
          f"кроп {args.size}x{args.size} | воркеров {args.workers}")

    stats = {}
    t0 = time.time()
    tasks = [(r, args.size, args.frames) for r in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process, *zip(*tasks)), 1):
            stats[res] = stats.get(res, 0) + 1
            if i % 200 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  {i}/{len(tasks)} | {stats} | {i / el:.1f} клип/с",
                      flush=True)
    print(f"\nготово за {time.time() - t0:.0f} с: {stats}")
    print(f"каталог: {OUT}")


if __name__ == "__main__":
    sys.exit(main())
