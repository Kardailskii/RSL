# -*- coding: utf-8 -*-
"""Бенчмарк живого цикла pose_hands.py на видеофайле/камере.

Замеряет полный пайплайн (детекция + признаки + ансамбль + HUD) и печатает FPS.
Окно OpenCV подавляется, поэтому можно запускать на сервере/в консоли.

Примеры:
    python tools/bench_loops.py
    python tools/bench_loops.py --video data/bukva/trimmed/<id>.mp4 --frames 120
    python tools/bench_loops.py --camera 0 --frames 60
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph  # noqa: E402

_UI_FUNCS = ("namedWindow", "resizeWindow", "setWindowProperty",
             "destroyAllWindows")


class CountingCap:
    """Обёртка VideoCapture: считает прочитанные кадры и умеет остановиться."""

    def __init__(self, source, max_frames=0, opener=None, *args, **kwargs):
        self._cap = (opener or cv2.VideoCapture)(source, *args, **kwargs)
        self.max_frames = int(max_frames or 0)
        self.n = 0

    def read(self):
        if self.max_frames and self.n >= self.max_frames:
            return False, None
        ok, frame = self._cap.read()
        if ok:
            self.n += 1
        return ok, frame

    def __getattr__(self, name):
        return getattr(self._cap, name)


def patch_ui():
    for name in _UI_FUNCS:
        setattr(cv2, name, lambda *a, **k: None)
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda *a, **k: -1


def find_default_video():
    patterns = (
        os.path.join(ROOT, "data", "bukva", "trimmed", "*.mp4"),
        os.path.join(ROOT, "data", "bukva", "*.mp4"),
    )
    for pattern in patterns:
        files = sorted(glob.glob(pattern))
        if files:
            return files[0]
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description="Бенчмарк pose_hands.py")
    ap.add_argument("--video", default="", help="путь к видеофайлу")
    ap.add_argument("--camera", type=int, default=None, help="номер камеры")
    ap.add_argument("--frames", type=int, default=60, help="сколько кадров обработать")
    ap.add_argument("--no-letters", action="store_true", help="без классификатора букв")
    args = ap.parse_args(argv)

    source = str(args.camera) if args.camera is not None else (args.video or find_default_video())
    if not source:
        print("не найден видеофайл. Укажи --video <path> или --camera 0")
        return 2
    if not source.isdigit() and not os.path.exists(source):
        print("нет файла:", source)
        return 2

    # source должен быть относительным для main, если это файл
    run_source = source
    if not source.isdigit():
        run_source = os.path.abspath(source)

    patch_ui()
    real_cap = cv2.VideoCapture
    caps = []

    def cap_factory(src=0, *a, **k):
        cap = CountingCap(src, args.frames, real_cap, *a)
        caps.append(cap)
        return cap

    # pose_hands.open_camera() вызывает cv2.VideoCapture(source[, backend])
    cv2.VideoCapture = lambda src=0, *a, **k: cap_factory(src, *a, **k)

    app_args = [run_source, "--no-coords", "--no-preview"]
    if args.no_letters:
        app_args.append("--no-letters")

    print(f"источник: {source} | кадров: {args.frames}")
    t0 = time.perf_counter()
    try:
        ph.main(app_args)
    finally:
        cv2.VideoCapture = real_cap
    dt = max(time.perf_counter() - t0, 1e-6)
    n = max((c.n for c in caps), default=0)
    print(f"\nобработано кадров: {n} | время: {dt:.2f} с | FPS: {n / dt:.1f}")
    print("(включая прогрев моделей; для чистого FPS увеличь --frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
