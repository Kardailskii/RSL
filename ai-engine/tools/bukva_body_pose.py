# -*- coding: utf-8 -*-
"""Извлечение позы тела (17 точек COCO) из Bukva-видео.

Нужна для признаков «положение кисти относительно тела/лица».
Результат: data/bukva_dactyl/body/<id>.npz -> pose (T,17,3) в пикселях + conf.

Запуск:
    python tools/bukva_body_pose.py            # все видео, которых ещё нет
    python tools/bukva_body_pose.py --limit 50
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS = os.path.join(ROOT, "data", "bukva", "trimmed")
OUT = os.path.join(ROOT, "data", "bukva_dactyl", "body")
POSE_MODEL = os.path.join(ROOT, "models", "yolo26n-pose.pt")
IMGSZ = 320          # поза нужна «примерно» — 320 достаточно и быстро
CONF = 0.25


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bukva видео -> поза тела (npz)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    os.makedirs(OUT, exist_ok=True)
    import torch
    from ultralytics import YOLO

    device = 0 if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"
    model = YOLO(POSE_MODEL)

    files = sorted(os.listdir(VIDEOS))
    files = [f for f in files if f.endswith(".mp4")]
    todo = [f for f in files
            if not os.path.exists(os.path.join(OUT, os.path.splitext(f)[0] + ".npz"))]
    if args.limit:
        todo = todo[:args.limit]
    print(f"видео всего {len(files)} | осталось обработать {len(todo)}")

    t0 = time.perf_counter()
    done = 0
    for n, fname in enumerate(todo, 1):
        vid = os.path.splitext(fname)[0]
        cap = cv2.VideoCapture(os.path.join(VIDEOS, fname))
        if not cap.isOpened():
            continue
        poses = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model(frame, imgsz=IMGSZ, conf=CONF, max_det=1, verbose=False,
                        device=device)[0]
            pts = np.zeros((17, 3), np.float32)
            if res.keypoints is not None and len(res.keypoints.data):
                k = res.keypoints.data[0].cpu().numpy()
                if k.shape[0] >= 17:
                    pts[:] = k[:17]
            poses.append(pts)
        cap.release()
        if not poses:
            continue
        np.savez_compressed(os.path.join(OUT, vid + ".npz"),
                            pose=np.stack(poses))
        done += 1
        if n % 20 == 0 or n == len(todo):
            el = time.perf_counter() - t0
            print(f"  {n}/{len(todo)} | сохранено {done} | {el:.0f} с | "
                  f"{n / max(el, 1e-6):.1f} видео/с")
    print("готово:", done, "файлов позы в", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
