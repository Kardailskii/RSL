# -*- coding: utf-8 -*-
"""Калибровка весов ансамбля букв: честная 2-fold по исполнителям.

Считает вероятности каждой из 5 групп один раз (кэш в %TEMP%), затем
подбирает веса на одной половине исполнителей и меряет на другой.
Веса подбираются минимизацией NLL (выпуклая задача) — точность только меряется.

Запуск: python tools/calibrate_weights.py [--no-cache]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import train as tr  # noqa: E402
import eval_ensemble as E  # noqa: E402

CACHE = os.path.join(os.environ.get("TEMP", "."), "opencode", "family_probs.npz")
BASE_W = np.array([f[3] for f in E.MODEL_FILES], dtype=np.float64)


def collect():
    data_dirs = [os.path.join(ROOT, "data", "slovo_dactyl"),
                 os.path.join(ROOT, "data", "bukva_dactyl_canon")]
    rows, labels = tr.load_datasets(data_dirs)
    test_rows = [r for r in rows if r["split"] == "test"]
    lf.set_version("v1")
    samples, _ = tr.build_samples(test_rows)
    n_frames = 64

    groups = []
    for name, filename, n_nets, _w in E.MODEL_FILES:
        models, glabels, gcfg = E.load_group(filename, n_nets)
        if labels == glabels:
            groups.append((name, models))
        n_frames = gcfg.get("frames", n_frames)

    probs = np.zeros((len(groups), len(samples), len(labels)), np.float32)
    y = np.zeros(len(samples), np.int64)
    users = []
    with torch.inference_mode():
        for i, (raw, yy, user, _vid, _ds) in enumerate(samples):
            y[i] = yy
            users.append(user)
            x = lf.with_velocity(lf.resample(raw, n_frames))
            for gi, (name, models) in enumerate(groups):
                xs = lf.to_hand_window(x) if name == "hand" else x
                xb = torch.from_numpy(np.ascontiguousarray(xs))[None]
                p = np.mean([torch.softmax(m(xb), 1)[0].numpy() for m in models], axis=0)
                probs[gi, i] = p
    names = [g[0] for g in groups]
    return probs, y, np.array(users), labels, names


def blend(weights, probs, idx=None):
    p = probs if idx is None else probs[:, idx]
    w = weights / weights.sum()
    return np.tensordot(w, p, axes=(0, 0))


def nll(weights, probs, y, idx):
    p = blend(weights, probs, idx)
    p = np.clip(p, 1e-9, 1.0)
    return -np.log(p[np.arange(len(idx)), y[idx]]).mean()


def fit(probs, y, idx):
    n = probs.shape[0]
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    bounds = [(0.0, 1.0)] * n
    best = None
    for start in (np.ones(n) / n, BASE_W / BASE_W.sum()):
        r = minimize(nll, start, args=(probs, y, idx), method="SLSQP",
                     bounds=bounds, constraints=cons,
                     options={"maxiter": 300, "ftol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    return best.x / best.x.sum()


def acc(weights, probs, y, idx):
    return float((blend(weights, probs, idx).argmax(1) == y[idx]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    if os.path.exists(CACHE) and not args.no_cache:
        d = np.load(CACHE, allow_pickle=True)
        probs, y, users, labels, names = d["probs"], d["y"], d["users"], list(d["labels"]), list(d["names"])
        print(f"кэш: {CACHE}")
    else:
        probs, y, users, labels, names = collect()
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.savez(CACHE, probs=probs, y=y, users=users, labels=labels, names=names)

    print(f"клипов: {len(y)} | групп: {names} | классов: {len(labels)}")
    print("базовые веса:", dict(zip(names, np.round(BASE_W / BASE_W.sum(), 3))))

    uniq = np.array(sorted(set(users)))
    print(f"исполнителей: {len(uniq)}")
    folds = {u: i % 2 for i, u in enumerate(uniq)}
    fold_id = np.array([folds[u] for u in users])

    all_idx = np.arange(len(y))
    base_acc = acc(BASE_W, probs, y, all_idx)
    print(f"\nбазовая точность (все 429): {base_acc:.3f}")

    results = []
    for f in (0, 1):
        tr_idx = all_idx[fold_id != f]
        te_idx = all_idx[fold_id == f]
        w = fit(probs, y, tr_idx)
        a_fit = acc(w, probs, y, te_idx)
        a_base = acc(BASE_W, probs, y, te_idx)
        results.append((a_fit, a_base))
        print(f"\nfold {f}: fit {len(tr_idx)} / test {len(te_idx)} исп. {len(set(users[te_idx]))}")
        print("  веса:", dict(zip(names, np.round(w, 3))))
        print(f"  на отложенной половине: базовые {a_base:.3f} -> подобранные {a_fit:.3f}")

    cv_fit = float(np.mean([r[0] for r in results]))
    cv_base = float(np.mean([r[1] for r in results]))
    print(f"\nCV по половинам: базовые {cv_base:.3f} -> подобранные {cv_fit:.3f}")

    w_all = fit(probs, y, all_idx)
    print("веса на всех 429 (для справки):", dict(zip(names, np.round(w_all, 3))))
    print(f"точность с ними на всех 429: {acc(w_all, probs, y, all_idx):.3f}")


if __name__ == "__main__":
    sys.exit(main())
