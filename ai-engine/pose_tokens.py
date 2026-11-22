# -*- coding: utf-8 -*-
"""Pose-токены для слов и букв: 2 кисти + тело, без «одной кисти 56/111».

Кадр раскладывается на 3 part-токена:
    левая кисть (48), правая кисть (48), тело (35).

Кисть (48):
    42 — канонизированные x,y (запястье в 0, ладонь = 1, поворот вверх);
    2  — запястье в долях кадра;
    1  — размер ладони в долях высоты;
    2  — cos/sin угла ладони;
    1  — presence.

Тело (35): 17 точек COCO (x/w, y/h) + presence.
Если тела нет (Slovo words), тело нулевое, body_mask=0.

Запуск самопроверки:
    python pose_tokens.py
"""
from __future__ import annotations

import os

import numpy as np

HAND_POINTS = 21
BODY_POINTS = 17
HAND_FEAT_DIM = 48
BODY_FEAT_DIM = 35
PARTS = 3

# Компактная мимика: 20 ключевых точек MediaPipe FaceMesh + геометрия.
FACE_POINTS = (
    33, 133, 159, 145, 362, 263, 386, 374,   # глаза
    70, 63, 105, 66, 336, 296, 334, 293,     # брови
    1, 61, 291, 13, 14, 152, 234, 454,       # нос/рот/подбородок/щёки
)
FACE_FEAT_DIM = len(FACE_POINTS) * 2 + 8 + 1

# MediaPipe Pose (33) -> COCO 17, чтобы live body и dataset совпадали.
MP_POSE_TO_COCO = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


def _finite(a):
    return a is not None and np.isfinite(a).all()


def to_pixels(hands, width, height):
    """Slovo/Bukva могут хранить 0..1; приводим к пикселям."""
    h = np.asarray(hands, np.float32)
    if h.size and width > 2 and height > 2 and np.nanmax(h[..., :2]) <= 2.0:
        h = h.copy()
        h[..., 0] *= float(width)
        h[..., 1] *= float(height)
    return h


def canonical_hand(kpts):
    """(21,3) pixels -> (42,) canonical x,y, или None."""
    k = np.asarray(kpts, np.float32)
    if k.ndim != 2 or k.shape[0] != HAND_POINTS or not _finite(k[:, :2]):
        return None
    xy = k[:, :2]
    wrist = xy[0]
    vec = xy[9] - wrist
    palm = float(np.hypot(vec[0], vec[1]))
    if not np.isfinite(palm) or palm < 1e-6:
        return None
    phi = -np.pi / 2.0 - np.arctan2(float(vec[1]), float(vec[0]))
    c, s = np.cos(phi), np.sin(phi)
    norm = (xy - wrist) / palm
    x = norm[:, 0] * c - norm[:, 1] * s
    y = norm[:, 0] * s + norm[:, 1] * c
    return np.concatenate([x, y]).astype(np.float32)


def hand_features(kpts, width, height):
    """(21,3) pixels -> (48,)."""
    out = np.zeros(HAND_FEAT_DIM, np.float32)
    if kpts is None or width <= 1 or height <= 1:
        return out
    k = np.asarray(kpts, np.float32)
    canon = canonical_hand(k)
    if canon is None:
        return out
    wrist = k[0, :2]
    vec = k[9, :2] - wrist
    palm = float(np.hypot(vec[0], vec[1]))
    if palm < 1e-6:
        return out
    out[:42] = canon
    out[42] = wrist[0] / float(width)
    out[43] = wrist[1] / float(height)
    out[44] = palm / float(height)
    ang = float(np.arctan2(vec[1], vec[0]))
    out[45] = np.cos(ang)
    out[46] = np.sin(ang)
    out[47] = 1.0
    return out


def body_features(kpts, width, height):
    """(17,3) pixels -> (35,)."""
    out = np.zeros(BODY_FEAT_DIM, np.float32)
    if kpts is None or width <= 1 or height <= 1:
        return out
    b = np.asarray(kpts, np.float32)
    if b.ndim != 2 or b.shape[0] < BODY_POINTS or not _finite(b[:BODY_POINTS, :2]):
        return out
    xy = b[:BODY_POINTS, :2].copy()
    xy[:, 0] /= float(width)
    xy[:, 1] /= float(height)
    out[:34] = xy.reshape(-1)
    out[34] = 1.0
    return out


def face_features(face):
    """(468,3) -> (FACE_FEAT_DIM,) компактной мимики.

    Координаты нормализуются относительно носа и размера лица, поэтому
    не зависят от разрешения кадра и положения человека.
    """
    out = np.zeros(FACE_FEAT_DIM, np.float32)
    if face is None:
        return out
    f = np.asarray(face, np.float32)
    if f.ndim != 2 or f.shape[0] < 468 or not _finite(f[:468, :2]):
        return out
    nose = f[1, :2]
    # масштаб лица: расстояние между щеками (234/454), запасной — bbox
    scale = float(np.hypot(*(f[234, :2] - f[454, :2])))
    if scale < 1e-6:
        xy = f[:468, :2]
        scale = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
    if scale < 1e-6:
        return out
    pts = (f[list(FACE_POINTS), :2] - nose) / scale
    out[:len(FACE_POINTS) * 2] = pts.reshape(-1)
    k = len(FACE_POINTS) * 2
    mouth_open = float(np.hypot(*(f[13, :2] - f[14, :2])) / scale)
    mouth_width = float(np.hypot(*(f[61, :2] - f[291, :2])) / scale)
    smile = float(((f[61, 1] + f[291, 1]) / 2 - f[13, 1]) / scale)
    eye_l = float(np.hypot(*(f[159, :2] - f[145, :2])) / scale)
    eye_r = float(np.hypot(*(f[386, :2] - f[374, :2])) / scale)
    brow_l = float((f[159, 1] - f[105, 1]) / scale)
    brow_r = float((f[386, 1] - f[334, 1]) / scale)
    roll = float(np.arctan2(f[263, 1] - f[33, 1], f[263, 0] - f[33, 0]))
    out[k:k + 8] = (mouth_open, mouth_width, smile, eye_l, eye_r,
                    brow_l, brow_r, roll)
    out[-1] = 1.0
    return out


def order_hands(hands, mask):
    """Упорядочить две кисти по x (левая = меньший x); одну не двигаем."""
    h = np.asarray(hands, np.float32)
    m = np.asarray(mask, np.float32)
    if h.shape[1] < 2:
        return h, m
    xs = []
    for slot in range(2):
        valid = m[:, slot] > 0.5
        xs.append(float(np.nanmean(h[valid, slot, :, 0])) if valid.any() else np.nan)
    if np.isfinite(xs[0]) and np.isfinite(xs[1]) and xs[0] > xs[1]:
        h = h[:, ::-1].copy()
        m = m[:, ::-1].copy()
    return h, m


def clip_to_parts(hands, mask, body=None, width=1, height=1):
    """(T,2,21,3), (T,2) -> hands (T,2,48), hand_mask (T,2), body (T,35), body_mask (T,)."""
    h = to_pixels(hands, width, height)
    m = np.asarray(mask, np.float32)
    if h.shape[0] == 0:
        return (np.zeros((0, 2, HAND_FEAT_DIM), np.float32),
                np.zeros((0, 2), np.float32),
                np.zeros((0, BODY_FEAT_DIM), np.float32),
                np.zeros((0,), np.float32))
    h, m = order_hands(h, m)
    t = h.shape[0]
    hf = np.zeros((t, 2, HAND_FEAT_DIM), np.float32)
    hm = np.zeros((t, 2), np.float32)
    for i in range(t):
        for slot in range(2):
            if m[i, slot] > 0.5:
                feat = hand_features(h[i, slot], width, height)
                if feat[-1] > 0.5:
                    hf[i, slot] = feat
                    hm[i, slot] = 1.0
    bf = np.zeros((t, BODY_FEAT_DIM), np.float32)
    bm = np.zeros(t, np.float32)
    if body is not None:
        b = np.asarray(body, np.float32)
        if b.ndim == 3 and b.shape[0] >= t:
            b = to_pixels(b, width, height)
            for i in range(t):
                feat = body_features(b[i], width, height)
                if feat[-1] > 0.5:
                    bf[i] = feat
                    bm[i] = 1.0
    return hf, hm, bf, bm


def resample_parts(hf, hm, bf, bm, n_frames):
    """Линейная индексация по времени (для фиксированного окна)."""
    t = hf.shape[0]
    if t <= 0:
        return (np.zeros((n_frames, 2, HAND_FEAT_DIM), np.float32),
                np.zeros((n_frames, 2), np.float32),
                np.zeros((n_frames, BODY_FEAT_DIM), np.float32),
                np.zeros(n_frames, np.float32))
    if t == n_frames:
        return hf, hm, bf, bm
    idx = np.linspace(0, t - 1, n_frames).round().astype(np.int64)
    return hf[idx], hm[idx], bf[idx], bm[idx]


def augment_parts(hf, hm, bf, bm, rng, mirror_prob=0.25):
    """Шум/дропаут/зеркало. hf: (T,2,48)."""
    hf = hf.copy()
    hm = hm.copy()
    bf = bf.copy()
    bm = bm.copy()
    t = hf.shape[0]

    # зеркало: меняем кисти местами и отражаем канонический x
    if rng.random() < mirror_prob:
        hf = hf[:, ::-1].copy()
        hm = hm[:, ::-1].copy()
        hf[..., :21] *= -1.0
        hf[..., 42] = 1.0 - hf[..., 42]
        hf[..., 45] *= -1.0

    # шум по координатам
    hf[..., :47] += rng.normal(0.0, 0.008, size=hf[..., :47].shape).astype(np.float32)
    bf[..., :34] += rng.normal(0.0, 0.004, size=bf[..., :34].shape).astype(np.float32)

    # dropout кадров
    if t > 8 and rng.random() < 0.5:
        n = max(1, int(round(t * rng.uniform(0.02, 0.08))))
        idx = rng.choice(t, size=n, replace=False)
        hf[idx] = 0.0
        hm[idx] = 0.0
        bf[idx] = 0.0
        bm[idx] = 0.0

    # dropout одной руки
    if rng.random() < 0.25:
        slot = int(rng.integers(0, 2))
        hf[:, slot] = 0.0
        hm[:, slot] = 0.0
    return hf, hm, bf, bm


class PoseWordDataset:
    """Минимальный torch Dataset без зависимости от torch в этом модуле.

    train_words.py оборачивает его в torch.utils.data.Dataset.
    """

    def __init__(self, rows, labels, n_frames=96, train=False, seed=42):
        self.rows = list(rows)
        self.labels = labels
        self.n_frames = int(n_frames)
        self.train = bool(train)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        r = self.rows[i]
        z = np.load(r["path"])
        hands = np.asarray(z["hands"], np.float32)
        mask = np.asarray(z["mask"], np.float32)
        body = None
        body_path = r.get("body_path")
        if body_path and os.path.exists(body_path):
            try:
                body = np.load(body_path)["pose"]
            except Exception:  # noqa: BLE001
                body = None
        w, h = int(r.get("width") or 1), int(r.get("height") or 1)
        hf, hm, bf, bm = clip_to_parts(hands, mask, body=body, width=w, height=h)
        if self.train:
            # случайная скорость: обрезаем/повторяем время до ресемпла
            t = hf.shape[0]
            if t > 4:
                speed = self.rng.uniform(0.85, 1.15)
                new_t = max(4, int(round(t * speed)))
                idx = np.linspace(0, t - 1, new_t).round().astype(np.int64)
                hf, hm, bf, bm = hf[idx], hm[idx], bf[idx], bm[idx]
            hf, hm, bf, bm = augment_parts(
                hf, hm, bf, bm, self.rng, mirror_prob=0.25)
        hf, hm, bf, bm = resample_parts(hf, hm, bf, bm, self.n_frames)
        y = int(r["label_id_core"])
        return hf, hm, bf, bm, y


class PoseFullDataset:
    """Слова с body/face: hands + body + face + task/label."""

    def __init__(self, rows, n_frames=96, train=False, seed=42,
                 body_dropout=0.25, face_dropout=0.25):
        self.rows = list(rows)
        self.n_frames = int(n_frames)
        self.train = bool(train)
        self.rng = np.random.default_rng(seed)
        self.body_dropout = float(body_dropout)
        self.face_dropout = float(face_dropout)

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        r = self.rows[i]
        z = np.load(r["path"])
        hands = np.asarray(z["hands"], np.float32)
        mask = np.asarray(z["mask"], np.float32)
        w, h = int(r.get("width") or 1), int(r.get("height") or 1)
        hf, hm, _, _ = clip_to_parts(hands, mask, body=None, width=w, height=h)
        t = hf.shape[0]
        body = np.asarray(z["body"], np.float32) if "body" in z else np.zeros((t, 17, 3), np.float32)
        bm = np.asarray(z["body_mask"], np.float32) if "body_mask" in z else np.zeros(t, np.float32)
        body = to_pixels(body, w, h)
        bf = np.zeros((t, BODY_FEAT_DIM), np.float32)
        for j in range(min(t, body.shape[0], bm.shape[0])):
            if bm[j] > 0.5:
                feat = body_features(body[j], w, h)
                if feat[-1] > 0.5:
                    bf[j] = feat
                else:
                    bm[j] = 0.0
        ff = np.asarray(z["face"], np.float32) if "face" in z else np.zeros((t, FACE_FEAT_DIM), np.float32)
        fm = np.asarray(z["face_mask"], np.float32) if "face_mask" in z else np.zeros(t, np.float32)
        if ff.shape[0] != t:
            t2 = min(t, ff.shape[0], fm.shape[0])
            hf, hm, bf, bm, ff, fm = hf[:t2], hm[:t2], bf[:t2], bm[:t2], ff[:t2], fm[:t2]
            t = t2
        if self.train and t > 4:
            speed = self.rng.uniform(0.85, 1.15)
            new_t = max(4, int(round(t * speed)))
            idx = np.linspace(0, t - 1, new_t).round().astype(np.int64)
            hf, hm, bf, bm, ff, fm = hf[idx], hm[idx], bf[idx], bm[idx], ff[idx], fm[idx]
            hf, hm, bf, bm = augment_parts(hf, hm, bf, bm, self.rng, mirror_prob=0.0)
            ff = ff + self.rng.normal(0, 0.01, size=ff.shape).astype(np.float32)
            if self.rng.random() < self.face_dropout:
                fm[:] = 0.0
                ff[:] = 0.0
            if self.rng.random() < self.body_dropout:
                bm[:] = 0.0
                bf[:] = 0.0
                bm[:] = 0.0
        hf, hm, bf, bm = resample_parts(hf, hm, bf, bm, self.n_frames)
        ff, fm = resample_parts(
            ff.reshape(ff.shape[0], 1, -1),
            fm.reshape(fm.shape[0], 1),
            np.zeros((ff.shape[0], 1, 1), np.float32),
            np.zeros(ff.shape[0], np.float32),
            self.n_frames,
        )[:2]
        ff = ff[:, 0, :]
        fm = fm[:, 0]
        return hf, hm, bf, bm, ff, fm, int(r["label_id_core"]), int(r["task"])



def _self_test():
    rng = np.random.default_rng(0)
    hands = rng.normal(0.5, 0.1, (40, 2, 21, 3)).astype(np.float32)
    mask = np.ones((40, 2), np.float32)
    body = rng.normal(0.5, 0.1, (40, 17, 3)).astype(np.float32)
    hf, hm, bf, bm = clip_to_parts(hands, mask, body=body, width=640, height=480)
    print("parts:", hf.shape, hm.shape, bf.shape, bm.shape)
    hf2, hm2, bf2, bm2 = resample_parts(hf, hm, bf, bm, 96)
    print("resampled:", hf2.shape, hm2.shape, bf2.shape, bm2.shape)
    assert hf2.shape == (96, 2, HAND_FEAT_DIM)
    assert bf2.shape == (96, BODY_FEAT_DIM)
    assert np.isfinite(hf2).all() and np.isfinite(bf2).all()


if __name__ == "__main__":
    _self_test()
