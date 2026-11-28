"""Полнокадровый детектор кисти для букв (без импорта pose_hands)."""

from __future__ import annotations

import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_TASK = os.path.join(ROOT, "models", "hand_landmarker.task")

_lm = None
_prev = None
_miss = 0
_prev_pts = None
_prev_area = 0.0
_hold = 0


def _landmarker():
    global _lm
    if _lm is None:
        _lm = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=HAND_TASK),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.3,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3))
    return _lm


def reset():
    global _prev, _miss, _prev_pts, _prev_area, _hold
    _prev = None
    _miss = 0
    _prev_pts = None
    _prev_area = 0.0
    _hold = 0


def detect(frame, min_score=0.6, min_size=0.05):
    """Кадр BGR -> (21,3) в пикселях или None.

    Держит ту же руку, что и в прошлом кадре: при двух руках выбирает
    ближайшую к прошлому запястью, иначе — самую уверенную. Отбрасывает
    слабые и слишком маленькие «руки» (лицо, одежда).
    """
    global _prev, _miss, _prev_pts, _prev_area, _hold
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = _landmarker().detect(img)
    if not res.hand_landmarks:
        _miss += 1
        if _miss > 15:
            _prev = None
        return None
    h, w = frame.shape[:2]
    from rsl2.hand_check import get_verifier
    ver = get_verifier(0.12)
    cands = []
    for i, landmarks in enumerate(res.hand_landmarks[:2]):
        score = 0.0
        if res.handedness and i < len(res.handedness) and res.handedness[i]:
            score = float(res.handedness[i][0].score)
        if score < min_score:
            continue
        pts = np.array([[p.x * w, p.y * h, p.z * w] for p in landmarks], np.float32)
        if (pts[:, 0].max() - pts[:, 0].min()) < min_size * w:
            continue
        if (pts[:, 1].max() - pts[:, 1].min()) < min_size * h:
            continue
        if not ver.ok(frame, pts):
            continue
        cur = pts[0, :2]
        dist = float(np.hypot(*(cur - _prev))) if _prev is not None else 1e9
        cands.append((dist, -score, pts))
    if not cands:
        _miss += 1
        if _miss > 15:
            _prev = None
        return None
    _miss = 0
    pts = min(cands, key=lambda c: (c[0], c[1]))[2]
    area = float((pts[:, 0].max() - pts[:, 0].min()) * (pts[:, 1].max() - pts[:, 1].min()))
    dist = float(np.hypot(*(pts[0, :2] - _prev))) if _prev is not None else 1e9
    if (_prev_pts is not None and _prev_area > 0 and area < 0.55 * _prev_area
            and dist < 0.10 * w and _hold < 4):
        _hold += 1
        return _prev_pts.copy()
    _hold = 0
    _prev = pts[0, :2].copy()
    _prev_pts = pts.copy()
    _prev_area = area
    return pts
