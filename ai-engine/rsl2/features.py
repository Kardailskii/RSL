"""Признаки v4 для RSL-2: обе руки + глубина + тело + мимика.

Отличия от v3 (101):
  * image-z каждой кисти (MediaPipe z, нормированный на длину ладони);
  * world-z каждой кисти (метрические world landmarks HandLandmarker);
  * лицо: 57 признаков из pose_tokens.face_features (мимика, брови, глаза).

Раскладка кадра (242):
  [0:101]    v3: левая кисть 47, правая 47, тело 7
  [101:122]  image-z левой (21)
  [122:143]  image-z правой (21)
  [143:164]  world-z левой (21)
  [164:185]  world-z правой (21)
  [185:242]  лицо 57 (последний — presence)

Со скоростями: 485 = 2 * 242 + 1.
"""

from __future__ import annotations

import math

import numpy as np

import pose_tokens as pt

HAND_POINTS = 21
BODY_POINTS = 17
LEFT, RIGHT = 0, 1

HAND_DIM = 47
BODY_DIM = 7
V3_DIM = 2 * HAND_DIM + BODY_DIM          # 101
Z_DIM = HAND_POINTS                        # 21
FACE_DIM = 57

Z_OFF = V3_DIM                             # 101
WZ_OFF = Z_OFF + 2 * Z_DIM                 # 143
F_OFF = WZ_OFF + 2 * Z_DIM                 # 185
BASE_DIM = F_OFF + FACE_DIM                # 242
FRAME_DIM = BASE_DIM
FEATURE_DIM = 2 * BASE_DIM + 1             # 485
HAND_FEATURE_DIM = 2 * HAND_DIM + 1        # 95 (совместимость)

H0 = 0
H1 = HAND_DIM
B = 2 * HAND_DIM
PRES_L = H0 + 46
PRES_R = H1 + 46
PRES_B = B + 6
PRES_F = F_OFF + 56

WRIST = 0
MIDDLE_MCP = 9
NOSE = 0
L_SHOULDER = 5
R_SHOULDER = 6
L_HIP = 11
R_HIP = 12
BODY_CONF = 0.25


def canonical_hand(kpts):
    """(21,3) -> 42: запястье в 0, поворот на средний палец вверх, масштаб ладони."""
    xy = kpts[:, :2].astype(np.float64)
    wrist = xy[WRIST]
    vec = xy[MIDDLE_MCP] - wrist
    scale = float(np.linalg.norm(vec))
    if scale < 1e-6:
        return None
    phi = -math.pi / 2.0 - math.atan2(vec[1], vec[0])
    c, s = math.cos(phi), math.sin(phi)
    rot = np.array([[c, -s], [s, c]], np.float64)
    out = (xy - wrist) @ rot.T / scale
    return out.reshape(-1).astype(np.float32)


def hand_block(kpts, present, size=None):
    """Одна кисть -> 47 признаков (v3)."""
    out = np.zeros(HAND_DIM, np.float32)
    if not present or kpts is None:
        return out
    canon = canonical_hand(kpts)
    if canon is None:
        return out
    out[:42] = canon
    wrist = kpts[WRIST, :2].astype(np.float64)
    vec = kpts[MIDDLE_MCP, :2].astype(np.float64) - wrist
    ang = math.atan2(vec[1], vec[0])
    out[42] = math.cos(ang)
    out[43] = math.sin(ang)
    if size and size[0] > 0 and size[1] > 0:
        out[44] = wrist[0] / size[0]
        out[45] = wrist[1] / size[1]
    else:
        palm = float(np.linalg.norm(vec)) + 1e-6
        out[44] = wrist[0] / palm
        out[45] = wrist[1] / palm
    out[46] = 1.0
    return out


def z_block(kpts, present):
    """Z кисти -> 21: относительно запястья / длина ладони."""
    out = np.zeros(Z_DIM, np.float32)
    if not present or kpts is None:
        return out
    pts = np.asarray(kpts, np.float32)
    palm = float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST])) + 1e-6
    out[:] = (pts[:, 2] - pts[WRIST, 2]) / palm
    return out


def body_block(body, present=None):
    """Тело -> 7 признаков; нули, если плечи не найдены.

    Для live `present` — флаг тела от capture2 (в body третья колонка — confidence).
    Для Slovo `present` — body_mask (в body третья колонка — z, а не confidence).
    """
    out = np.zeros(BODY_DIM, np.float32)
    if body is None or len(body) < BODY_POINTS:
        return out
    conf = body[:, 2]
    if present is not None:
        if float(present) <= 0.5:
            return out
    elif conf[L_SHOULDER] < BODY_CONF or conf[R_SHOULDER] < BODY_CONF:
        return out
    l_sh = body[L_SHOULDER, :2].astype(np.float64)
    r_sh = body[R_SHOULDER, :2].astype(np.float64)
    sh_mid = (l_sh + r_sh) / 2.0
    width = float(np.linalg.norm(r_sh - l_sh)) + 1e-6
    out[0:2] = (body[NOSE, :2] - sh_mid) / width
    if conf[L_HIP] >= BODY_CONF and conf[R_HIP] >= BODY_CONF:
        hips = (body[L_HIP, :2] + body[R_HIP, :2]) / 2.0
        out[2:4] = (hips - sh_mid) / width
    ang = math.atan2(r_sh[1] - l_sh[1], r_sh[0] - l_sh[0])
    out[4] = math.cos(ang)
    out[5] = math.sin(ang)
    out[6] = 1.0
    return out


def face_block(face):
    """Лицо (468/478,3) -> 57; нули, если лица нет."""
    if face is None:
        return np.zeros(FACE_DIM, np.float32)
    try:
        return pt.face_features(np.asarray(face, np.float32)).astype(np.float32)
    except Exception:
        return np.zeros(FACE_DIM, np.float32)


def frame_feature(hands_t, present_t, body_t=None, size=None,
                  world_t=None, face_t=None, body_present=None):
    """Один кадр -> (242,)."""
    out = np.zeros(FRAME_DIM, np.float32)
    out[H0:H1] = hand_block(hands_t[LEFT], present_t[LEFT] > 0.5, size)
    out[H1:B] = hand_block(hands_t[RIGHT], present_t[RIGHT] > 0.5, size)
    out[B:V3_DIM] = body_block(body_t, body_present)
    out[Z_OFF:Z_OFF + Z_DIM] = z_block(hands_t[LEFT], present_t[LEFT] > 0.5)
    out[Z_OFF + Z_DIM:WZ_OFF] = z_block(hands_t[RIGHT], present_t[RIGHT] > 0.5)
    if world_t is not None:
        out[WZ_OFF:WZ_OFF + Z_DIM] = z_block(world_t[LEFT], present_t[LEFT] > 0.5)
        out[WZ_OFF + Z_DIM:F_OFF] = z_block(world_t[RIGHT], present_t[RIGHT] > 0.5)
    out[F_OFF:] = face_block(face_t)
    return out


def clip_features(hands, mask, body=None, size=None, world=None, face=None,
                  body_mask=None):
    """(T,2,21,3), (T,2), ... -> (T,242) или None."""
    hands = np.asarray(hands)
    T = len(hands)
    if T == 0:
        return None
    mask = np.asarray(mask) if mask is not None else np.ones((T, 2), np.float32)
    body = np.asarray(body) if body is not None else None
    world = np.asarray(world) if world is not None else None
    face = np.asarray(face) if face is not None else None
    body_mask = np.asarray(body_mask) if body_mask is not None else None
    if body is not None and len(body) != T:
        body = None
    if world is not None and len(world) != T:
        world = None
    if face is not None and len(face) != T:
        face = None
    if body_mask is not None and len(body_mask) != T:
        body_mask = None
    feats = np.zeros((T, FRAME_DIM), np.float32)
    for t in range(T):
        feats[t] = frame_feature(
            hands[t], mask[t],
            body_t=body[t] if body is not None else None,
            size=size,
            world_t=world[t] if world is not None else None,
            face_t=face[t] if face is not None else None,
            body_present=body_mask[t] if body_mask is not None else None)
    if feats[:, PRES_L].sum() + feats[:, PRES_R].sum() == 0:
        return None
    return feats


def with_velocity(feats):
    """(T,242) -> (T,485): признаки + скорость с маскировкой по presence."""
    feats = np.asarray(feats, np.float32)
    T = len(feats)
    out = np.zeros((T, FEATURE_DIM), np.float32)
    out[:, :BASE_DIM] = feats
    out[:, -1] = 1.0
    if T > 1:
        vel = feats[1:] - feats[:-1]
        ok = np.zeros((T - 1, BASE_DIM), np.float32)
        ok[:, H0:H1] = ((feats[1:, PRES_L] > 0.5) & (feats[:-1, PRES_L] > 0.5))[:, None]
        ok[:, H1:B] = ((feats[1:, PRES_R] > 0.5) & (feats[:-1, PRES_R] > 0.5))[:, None]
        ok[:, B:V3_DIM] = ((feats[1:, PRES_B] > 0.5) & (feats[:-1, PRES_B] > 0.5))[:, None]
        ok[:, Z_OFF:Z_OFF + Z_DIM] = ((feats[1:, PRES_L] > 0.5) & (feats[:-1, PRES_L] > 0.5))[:, None]
        ok[:, Z_OFF + Z_DIM:WZ_OFF] = ((feats[1:, PRES_R] > 0.5) & (feats[:-1, PRES_R] > 0.5))[:, None]
        ok[:, WZ_OFF:F_OFF] = ok[:, Z_OFF:WZ_OFF]
        ok[:, F_OFF:] = ((feats[1:, PRES_F] > 0.5) & (feats[:-1, PRES_F] > 0.5))[:, None]
        out[1:, BASE_DIM:BASE_DIM * 2] = vel * ok
    return out


def resample(feats, n_frames, rng=None):
    """Равномерно (или случайным окном при rng) привести клип к n кадрам."""
    T = len(feats)
    if T == 0:
        return None
    if T == n_frames:
        return feats.astype(np.float32)
    if rng is None or T <= n_frames:
        idx = np.linspace(0, T - 1, n_frames)
    else:
        lo = int(0.06 * T)
        hi = max(lo + n_frames, int(0.94 * T))
        hi = min(hi, T)
        start = int(rng.integers(lo, max(lo + 1, hi - n_frames + 1)))
        idx = np.arange(start, start + n_frames)
    idx = np.clip(np.round(idx).astype(int), 0, T - 1)
    return feats[idx].astype(np.float32)


def augment(feats, rng, noise=0.012, max_rot_deg=12.0, max_scale=0.08, drop=0.04):
    """Аугментация канонических блоков обеих рук; z/тело/лицо не трогаем."""
    out = feats.astype(np.float32).copy()
    T = len(out)
    angle = math.radians(rng.uniform(-max_rot_deg, max_rot_deg))
    scale = 1.0 + rng.uniform(-max_scale, max_scale)
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    rot = np.array([[c, -s], [s, c]], np.float32)
    for start in (H0, H1):
        block = out[:, start:start + 42].reshape(T, 21, 2)
        block = block @ rot.T
        out[:, start:start + 42] = block.reshape(T, 42)
        out[:, start:start + 42] += rng.normal(0.0, noise, (T, 42)).astype(np.float32)
        out[:, start + 42:start + 44] += rng.normal(0.0, noise, (T, 2)).astype(np.float32)
    if drop > 0:
        holes = rng.random(T) < drop
        out[holes] = 0.0
    return out


def to_hand_window(feats):
    """Для v4 руки уже разделены — совместимость со старым API."""
    return feats


def set_version(name):
    if name not in ("v4",):
        raise ValueError(f"rsl2.features поддерживает только v4, получено {name!r}")


def version():
    return "v4"
