# -*- coding: utf-8 -*-
"""Признаки кисти для классификатора букв (Slovo + Bukva + камера).

Канонизация: запястье -> центр, ладонь -> масштаб, поворот -> «вверх».
Часть дактильных букв отличается ориентацией ладони и её положением
относительно тела/лица (К, Д, Я, П, Л, Щ), поэтому дополнительно храним:
  - позицию запястья в кадре (в долях ладони),
  - ориентацию ладони (cos/sin угла),
  - положение кисти относительно ПЛЕЧ и НОСА (в долях ладони) + поворот торса.

Кадровый вектор (56):
  canon 42 + запястье 2 + ориентация 2 + тело 9 + body_presence 1 + presence 1.
Окно снимает ещё и скорости по всем 55 кадровым признакам -> 111.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

BODY_DIM = 9                 # тело/лицо относительно кисти
BASE_DIM = 2 * 21 + 2 + 2 + BODY_DIM   # 55 (без presence)
FRAME_DIM = BASE_DIM + 1     # 56
FEATURE_DIM = 2 * BASE_DIM + 1   # 111
HAND_FEATURE_DIM = 2 * 46 + 1    # 93 (без признаков тела)
_VERSION = "v1"
HAND_POINTS = 21
WRIST, MIDDLE_MCP = 0, 9
NOSE, L_SHOULDER, R_SHOULDER = 0, 5, 6
BODY_CONF = 0.25


def canonical_hand(kpts):
    """(21,3) в любых единицах -> (42,) канонических x,y (или None, если рука невалидна)."""
    k = np.asarray(kpts, np.float32)
    if k.ndim != 2 or k.shape[0] != HAND_POINTS:
        return None
    xy = k[:, :2]
    if not np.isfinite(xy).all():
        return None
    wrist = xy[WRIST]
    vec = xy[MIDDLE_MCP] - wrist
    scale = float(np.hypot(vec[0], vec[1]))
    if not np.isfinite(scale) or scale < 1e-6:
        return None

    phi = -math.pi / 2.0 - math.atan2(float(vec[1]), float(vec[0]))
    c, s = math.cos(phi), math.sin(phi)

    norm = (xy - wrist) / scale
    x = norm[:, 0] * c - norm[:, 1] * s
    y = norm[:, 0] * s + norm[:, 1] * c
    return np.concatenate([x, y]).astype(np.float32)


def body_block(kpts_body, wrist, palm):
    """Положение кисти относительно плеч/носа -> (9,) или None.

    Использует 17 точек COCO: нос 0, плечи 5/6. Если тело не найдено
    (Slovo, плохой кадр) — возвращаем None, признаки тела будут нулевые.
    """
    if kpts_body is None:
        return None
    b = np.asarray(kpts_body, np.float32)
    if b.ndim != 2 or b.shape[0] < 17:
        return None
    conf = b[:, 2] if b.shape[1] > 2 else np.ones(len(b), np.float32)
    need = [NOSE, L_SHOULDER, R_SHOULDER]
    if not np.isfinite(b[need, :2]).all() or (conf[need] < BODY_CONF).any():
        return None
    nose = b[NOSE, :2]
    lsh, rsh = b[L_SHOULDER, :2], b[R_SHOULDER, :2]
    sh_mid = (lsh + rsh) / 2.0
    out = np.zeros(BODY_DIM, np.float32)
    out[0:2] = (wrist - sh_mid) / palm     # кисть относительно середины плеч
    out[2:4] = (wrist - nose) / palm       # кисть относительно носа
    out[4] = np.linalg.norm(wrist - nose) / palm
    out[5] = np.linalg.norm(wrist - sh_mid) / palm
    torso = rsh - lsh
    ang = math.atan2(float(torso[1]), float(torso[0]))
    out[6] = math.cos(ang)                 # поворот торса
    out[7] = math.sin(ang)
    out[8] = 1.0                           # тело есть
    return out


def frame_feature(kpts, body=None):
    """(21,3) + поза тела (17,3) -> (56,) для v1, (108,) для v2."""
    out = np.zeros(FRAME_DIM, np.float32)
    pres = BASE_DIM
    feat = canonical_hand(kpts)
    if feat is None:
        return out
    k = np.asarray(kpts, np.float32)
    wrist = k[WRIST, :2]
    vec = k[MIDDLE_MCP, :2] - wrist
    palm = float(np.hypot(vec[0], vec[1]))
    if palm < 1e-6:
        return out
    ang = math.atan2(float(vec[1]), float(vec[0]))
    out[:42] = feat
    out[42:44] = wrist / palm
    out[44] = math.cos(ang)
    out[45] = math.sin(ang)
    blk = body_block(body, wrist, palm)
    if blk is not None:
        out[46:46 + BODY_DIM] = blk
    if _VERSION == "v2":
        out[55:55 + EXTRA_DIM] = _extra_hand(k, palm)
    out[pres] = 1.0
    return out


def _cos3(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
           (13, 14, 15, 16), (17, 18, 19, 20))
TIPS = (4, 8, 12, 16, 20)
EXTRA_DIM = 21 + 15 + 13 + 3     # z, углы суставов, расстояния, нормаль ладони


def _extra_hand(k, palm):
    """(21,3) -> (52,): глубина, изгибы пальцев, расстояния, нормаль ладони."""
    out = np.zeros(EXTRA_DIM, np.float32)
    wrist = k[WRIST]
    out[0:21] = (k[:, 2] - wrist[2]) / palm          # z относительно запястья
    j = 21
    for a, b, c, d in FINGERS:                       # 3 угла на палец
        out[j] = _cos3(k[a] - k[b], k[c] - k[b])
        out[j + 1] = _cos3(k[b] - k[c], k[d] - k[c])
        out[j + 2] = _cos3(wrist - k[a], k[b] - k[a])
        j += 3
    for t in TIPS:                                   # кончик -> запястье
        out[j] = float(np.linalg.norm(k[t] - wrist)) / palm
        j += 1
    for p, q in zip(TIPS[:-1], TIPS[1:]):            # соседние кончики
        out[j] = float(np.linalg.norm(k[p] - k[q])) / palm
        j += 1
    for t in TIPS[1:]:                               # большой -> остальные
        out[j] = float(np.linalg.norm(k[4] - k[t])) / palm
        j += 1
    n = np.cross(k[5] - wrist, k[17] - wrist)        # нормаль ладони
    nn = float(np.linalg.norm(n))
    out[j:j + 3] = n / nn if nn > 1e-6 else 0.0
    return out


def set_version(name):
    """Переключить набор признаков: 'v1' (56/111) или 'v2' (108/215)."""
    global _VERSION, BASE_DIM, FRAME_DIM, FEATURE_DIM, HAND_FEATURE_DIM
    if name not in ("v1", "v2"):
        raise ValueError(f"неизвестная версия признаков: {name}")
    _VERSION = name
    if name == "v2":
        BASE_DIM, FRAME_DIM = 107, 108
        FEATURE_DIM, HAND_FEATURE_DIM = 215, 197
    else:
        BASE_DIM, FRAME_DIM = 55, 56
        FEATURE_DIM, HAND_FEATURE_DIM = 111, 93


def version():
    return _VERSION


def to_hand_window(win):
    """Убрать блок тела: v1 (T,111)->(T,93), v2 (T,215)->(T,197)."""
    w = np.asarray(win, np.float32)
    if _VERSION == "v2":
        return np.concatenate([w[:, :46], w[:, 55:107],
                               w[:, 107:153], w[:, 162:214],
                               w[:, 214:215]], axis=1)
    return np.concatenate([w[:, :46], w[:, 55:101], w[:, 110:111]], axis=1)


def with_velocity(feats):
    """(T,56) -> (T,111): кадры, скорости, presence."""
    f = np.asarray(feats, np.float32)
    t = f.shape[0]
    out = np.zeros((t, FEATURE_DIM), np.float32)
    out[:, :BASE_DIM] = f[:, :BASE_DIM]
    out[:, 2 * BASE_DIM] = f[:, BASE_DIM]
    if t > 1:
        both = (f[1:, BASE_DIM] > 0.5) & (f[:-1, BASE_DIM] > 0.5)
        out[1:, BASE_DIM:2 * BASE_DIM] = (f[1:, :BASE_DIM] - f[:-1, :BASE_DIM]) * both[:, None]
    return out


def clip_features(hands, mask, body=None, prefer_slot=None):
    """Клип (T,2,21,3) + маска (T,2) [+ поза (T,17,3)] -> (T,56)."""
    t = hands.shape[0]
    feats = np.zeros((t, FRAME_DIM), np.float32)
    pres = BASE_DIM

    slots = [prefer_slot] if prefer_slot is not None else [0, 1]
    if prefer_slot is None:
        counts = [int((mask[:, s] > 0.5).sum()) for s in range(2)]
        best = int(np.argmax(counts))
        slots = [best, 1 - best]

    used = None
    for slot in slots:
        for i in range(t):
            if mask[i, slot] < 0.5:
                continue
            b = None if body is None else body[i]
            f = frame_feature(hands[i, slot], b)
            if f[pres] > 0.5:
                feats[i] = f
        if feats[:, pres].sum() >= t * 0.3:
            used = slot
            break
    if used is None:
        return None

    valid = feats[:, pres] > 0.5
    if not valid.any():
        return None
    idx = np.where(valid)[0]
    for i in range(t):
        if not valid[i]:
            nearest = idx[np.argmin(np.abs(idx - i))]
            feats[i, :pres] = feats[nearest, :pres]
            feats[i, pres] = 0.0
    return feats


def resample(feats, n_frames, rng=None):
    """Привести клип к фиксированной длине n_frames (равномерно по времени)."""
    t = feats.shape[0]
    if t == n_frames:
        return feats.copy()
    if rng is None:
        idx = np.linspace(0, t - 1, n_frames).astype(int)
    else:
        lo, hi = int(0.06 * (t - 1)), int(0.94 * (t - 1))
        start, end = rng.integers(0, max(1, lo + 1)), rng.integers(max(lo + 1, hi), t)
        idx = np.linspace(start, end, n_frames).astype(int)
    return feats[idx]


def augment(feats, rng, noise=0.012, max_rot_deg=12.0, max_scale=0.08, drop=0.04):
    """Аугментация кадровых признаков: шум, поворот, масштаб, провалы кадров."""
    out = feats.copy()
    pres = BASE_DIM
    rot = math.radians(rng.uniform(-max_rot_deg, max_rot_deg))
    scale = 1.0 + rng.uniform(-max_scale, max_scale)
    c, s = math.cos(rot), math.sin(rot)
    x = out[:, :21].copy()
    y = out[:, 21:42].copy()
    x, y = x * c - y * s, x * s + y * c
    out[:, :21] = x * scale
    out[:, 21:42] = y * scale
    out[:, :42] += rng.normal(0, noise, size=(out.shape[0], 42)).astype(np.float32)
    # лёгкий шум ориентации — устойчивость к наклону камеры
    ang_noise = rng.normal(0, 0.05, size=out.shape[0]).astype(np.float32)
    ang = np.arctan2(out[:, 45], out[:, 44]) + ang_noise
    out[:, 44] = np.cos(ang)
    out[:, 45] = np.sin(ang)
    for i in range(out.shape[0]):
        if rng.random() < drop:
            if i > 0:
                out[i, :pres] = out[i - 1, :pres]
            out[i, pres] = 0.0
    return out


def load_labels(data_dir):
    """{"0": "А", ...} -> [ "А", ... ] по индексам."""
    with open(os.path.join(data_dir, "labels.json"), encoding="utf-8") as f:
        raw = json.load(f)
    return [raw[str(i)] for i in range(len(raw))]
