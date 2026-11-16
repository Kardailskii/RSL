# -*- coding: utf-8 -*-
"""Сравнение скорости цикла recognize_letters.py и pose_hands.py на одних кадрах.

Оба запускаются без окна на fake-камере (реальные изображения с руками),
чтобы понять, почему в распознавании скелет может ощущаться медленнее.

Запуск: python tools/bench_loops.py
"""
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph          # noqa: E402
import recognize_letters as rl   # noqa: E402

FRAMES = [cv2.resize(cv2.imread(p), (960, 540))
          for p in sorted(glob.glob(r"D:\CV\datasets\hand-keypoints\images\val\*.jpg"))[:8]]
N = 40
stats = {}


class FakeCap:
    def __init__(self, *a, **k):
        self.i = 0

    def isOpened(self):
        return True

    def set(self, *a):
        pass

    def get(self, *a):
        return 30.0

    def read(self):
        if self.i >= N + 10:
            return False, None
        f = FRAMES[self.i % len(FRAMES)]
        self.i += 1
        time.sleep(1 / 60.0)          # как камера 60 fps
        return True, f.copy()

    def release(self):
        pass


def patch_cv2():
    cv2.VideoCapture = lambda *a, **k: FakeCap()
    cv2.namedWindow = lambda *a, **k: None
    cv2.resizeWindow = lambda *a, **k: None
    cv2.setWindowProperty = lambda *a, **k: None
    cv2.destroyAllWindows = lambda *a, **k: None
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda *a, **k: -1


def wrap(mod, name, key):
    fn = getattr(mod, name)

    def inner(*a, **k):
        t0 = time.perf_counter()
        r = fn(*a, **k)
        stats.setdefault(key, []).append(time.perf_counter() - t0)
        return r

    setattr(mod, name, inner)


# ---------- 1) recognize_letters ----------
patch_cv2()
stats.clear()
wrap(ph, "detect_hand_boxes", "yolo_hand")
wrap(ph, "detect_mp_hands", "mp")
t0 = time.perf_counter()
rl.main(["--no-window", "--max-frames", str(N), "--device", "cpu"])
dt_rec = time.perf_counter() - t0
rec_calls = {k: len(v) for k, v in stats.items()}
rec_ms = {k: 1000 * np.mean(v) for k, v in stats.items()}
print(f"\n[recognize_letters] кадров {N}, время {dt_rec:.2f} с -> {N/dt_rec:.1f} FPS")
for k, v in rec_ms.items():
    print(f"   {k}: {v:.1f} мс/вызов ({rec_calls[k]} вызовов)")
print(f"   остальное (классификатор/рисование/цикл): "
      f"{1000*dt_rec/N - (rec_ms.get('yolo_hand',0)*rec_calls.get('yolo_hand',0) + rec_ms.get('mp',0)*rec_calls.get('mp',0))/N:.1f} мс/кадр")

# ---------- 2) pose_hands ----------
patch_cv2()
stats.clear()
ph.FOCUS_ENABLED = False       # чтобы мерить чистую детекцию, а не эффект
t0 = time.perf_counter()
try:
    ph.main([])
except SystemExit:
    pass
dt_app = time.perf_counter() - t0
print(f"\n[pose_hands] кадров примерно {N}, время {dt_app:.2f} с")
