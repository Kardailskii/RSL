"""Автоматическое различение динамической буквы и похожего слова по движению.

Идея: «ты» — статичное указание, дактильная «З» — движение. Для пар
(З/ты, Ё/Е, Й/И, Щ/Ш) обучается маленький логистический классификатор на
признаках траектории. Он не заменяет распознаватель, а разрешает конкретную
пару, когда оба варианта выглядят правдоподобно.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "rsl2", "motion_pairs.json")

FEATURE_NAMES = (
    "frames", "step_mean", "step_med", "step_max", "path",
    "shape_mean", "shape_med", "shape_max", "static_frac",
    "dir_changes", "bbox", "net", "deviation",
    "end_frames", "end_step_mean", "end_step_med", "end_step_max", "end_path",
    "end_shape_mean", "end_shape_med", "end_shape_max", "end_static_frac",
    "end_dir_changes", "end_bbox", "end_net", "end_deviation",
)


def _describe(hf, hm):
    keep = [i for i in range(len(hf)) if hm[i] > 0.5 and hf[i, 47] > 0.5]
    if len(keep) < 6:
        return None
    hf = hf[keep]
    wrist = hf[:, 42:44]
    palm = max(float(np.median(hf[:, 44])), 1e-4)
    d = np.diff(wrist, axis=0) / palm
    step = np.linalg.norm(d, axis=1)
    shape = np.linalg.norm(np.diff(hf[:, :42], axis=0), axis=1)
    dx = np.sign(d[:, 0])
    dy = np.sign(d[:, 1])
    changes = 0
    for arr in (dx, dy):
        for i in range(1, len(arr)):
            if arr[i] != 0 and arr[i - 1] != 0 and arr[i] != arr[i - 1] and step[i] > 0.04:
                changes += 1
    if len(wrist) > 2:
        v = wrist[-1] - wrist[0]
        length = max(float(np.linalg.norm(v)), 1e-6)
        rel = wrist - wrist[0]
        dev = float(np.median(np.abs(v[0] * rel[:, 1] - v[1] * rel[:, 0]) / length) / palm)
    else:
        dev = 0.0
    bbox = max(float(wrist[:, 0].max() - wrist[:, 0].min()),
               float(wrist[:, 1].max() - wrist[:, 1].min())) / palm
    net = float(np.linalg.norm(wrist[-1] - wrist[0]) / palm)
    return [
        float(len(hf)), float(np.mean(step)), float(np.median(step)),
        float(np.max(step)), float(np.sum(step)), float(np.mean(shape)),
        float(np.median(shape)), float(np.max(shape)),
        float(np.mean(step < 0.02)), float(changes / max(1, len(step))),
        float(bbox), net, dev,
    ]


def features_from_hf(hf, hm, tail_only=False):
    """(T,48) кадровые признаки кисти + (T,) маска -> 26 чисел или None.

    Первая половина — середина жеста, вторая — последние 16 кадров (удержание).
    При tail_only=True — только последние 16 кадров: подход руки не учитывается.
    """
    hf = np.asarray(hf, np.float32)
    hm = np.asarray(hm, np.float32)
    keep = [i for i in range(len(hf)) if hm[i] > 0.5 and hf[i, 47] > 0.5]
    if len(keep) < 6:
        return None
    hf = hf[keep]
    hm = hm[keep]
    tail = _describe(hf[-16:], np.ones(min(16, len(hf)), np.float32))
    if tail is None:
        return None
    if tail_only:
        return tail
    a, b = int(len(hf) * 0.15), max(int(len(hf) * 0.85), int(len(hf) * 0.15) + 4)
    center = _describe(hf[a:b], np.ones(b - a, np.float32))
    if center is None:
        return None
    return center + tail


def segment_features(feats, tail_only=False):
    """feats из classify: список (hf (2,48), hm (2), ...) -> 13/26 чисел или None."""
    if not feats:
        return None
    hf = np.stack([f[0] for f in feats])
    hm = np.stack([f[1] for f in feats])
    best = None
    for slot in range(hf.shape[1]):
        vec = features_from_hf(hf[:, slot], hm[:, slot], tail_only=tail_only)
        if vec is not None:
            if best is None or vec[4] > best[4]:
                best = vec
    return best


@lru_cache(maxsize=4)
def load(path=DEFAULT_MODEL):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("pairs", [])


def _prob(model, vec):
    x = (np.asarray(vec, np.float32) - np.asarray(model["mean"], np.float32)) / np.asarray(
        model["scale"], np.float32)
    z = float(np.dot(x, np.asarray(model["coef"], np.float32)) + float(model["intercept"]))
    return 1.0 / (1.0 + np.exp(-z))


def resolve(lres, w_top, feats, models=None):
    """Вернуть ('letter'|'word', top) для известной пары или None."""
    if not lres or not w_top:
        return None
    models = load() if models is None else models
    if not models:
        return None
    scores = {lab: p for lab, p in lres[:4]}
    word, wc = w_top[0]
    vecs = {}
    for m in models:
        letter = m["letter"]
        other = m["other"]
        if letter not in scores:
            continue
        if m.get("kind", "word") == "word":
            # З путается именно с «ты»; другие слова не трогаем
            if word != other:
                continue
        else:
            # статичная буква-двойник сейчас первая, динамическая — в top-3
            if lres[0][0] != other:
                continue
        key = m.get("feature_set", "both")
        if key not in vecs:
            vecs[key] = segment_features(feats, tail_only=(key == "tail"))
        vec = vecs[key]
        if vec is None:
            continue
        prob = _prob(m, vec)
        if os.environ.get("MOTION_DEBUG"):
            print(f"[motion] {letter}/{other} p={prob:.3f} thr={m.get('threshold', 0.5)} "
                  f"shape={vec[6]:.2f} path={vec[4]:.2f} frames={vec[0]:.0f}", flush=True)
        if prob >= float(m.get("threshold", 0.5)):
            top = [(letter, max(float(scores[letter]), 0.55))]
            top += [(lab, p) for lab, p in lres if lab != letter][:4]
            return "letter", top
        if m.get("kind", "word") == "word":
            return "word", w_top
    return None
