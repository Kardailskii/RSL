# -*- coding: utf-8 -*-
"""Аудит ошибок ансамбля букв: recall по классам, путаницы, шумные метки.

Отдельно по датасетам (Bukva canon / Slovo), без обучения.
Вывод в консоль + JSON в %TEMP%\\opencode\\letter_audit.json.

Запуск: python tools/letter_audit.py
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import train as tr  # noqa: E402
import eval_ensemble as E  # noqa: E402

DEFAULT_DIRS = [
    os.path.join(ROOT, "data", "bukva_dactyl_canon"),
    os.path.join(ROOT, "data", "slovo_dactyl"),
]


def load_ensemble():
    groups, labels, n_frames = [], None, 64
    for name, filename, n_nets, weight in E.MODEL_FILES:
        models, labs, cfg = E.load_group(filename, n_nets)
        if labels is None:
            labels = labs
            n_frames = cfg["frames"]
        elif labs != labels:
            print(f"  группа {name}: метки не совпадают, пропуск")
            continue
        groups.append((name, models, weight, cfg))
        print(f"  {name}: {len(models)} сетей, вес {weight}")
    return groups, labels, n_frames


def predict(groups, labels, n_frames, samples, batch=32):
    out = []
    for i in range(0, len(samples), batch):
        chunk = samples[i:i + batch]
        xb = []
        for raw, *_ in chunk:
            x = lf.with_velocity(lf.resample(raw, n_frames)).astype(np.float32)
            xb.append(x[None])
        xb = torch.from_numpy(np.concatenate(xb))
        probs = np.zeros((len(chunk), len(labels)), np.float32)
        wsum = 0.0
        with torch.inference_mode():
            for name, models, weight, cfg in groups:
                if name == "hand":
                    xn = xb.numpy()
                    xs = torch.from_numpy(np.ascontiguousarray(np.stack(
                        [lf.to_hand_window(xn[i]) for i in range(len(xn))])))
                else:
                    xs = xb
                p = np.mean([torch.softmax(m(xs), -1).numpy() for m in models],
                            axis=0)
                probs += p * weight
                wsum += weight
        out.append(probs / wsum)
    return np.concatenate(out)


def audit_dir(path, groups, ens_labels, n_frames, tag):
    rows, ds_labels = tr.load_datasets([path])
    test_rows = [r for r in rows if r["split"] == "test"]
    samples, _ = tr.build_samples(test_rows)
    if not samples:
        print(f"\n{tag}: нет тестовых сэмплов")
        return None

    paths = {r.get("id") or r.get("attachment_id"): r.get("path", "")
             for r in test_rows}
    t0 = time.time()
    probs = predict(groups, ens_labels, n_frames, samples)
    dt = time.time() - t0

    true_ids, pred_ids, conf = [], [], []
    for (raw, y, _u, vid, _ds), p in zip(samples, probs):
        ch = ds_labels[int(y)]
        ti = ens_labels.index(ch) if ch in ens_labels else -1
        true_ids.append(ti)
        pred_ids.append(int(p.argmax()))
        conf.append(float(p.max()))

    true_ids = np.array(true_ids)
    pred_ids = np.array(pred_ids)
    conf = np.array(conf)
    ok = true_ids == pred_ids
    acc = ok.mean()

    print(f"\n=== {tag}: {len(samples)} клипов | acc {acc:.3f} | "
          f"{dt:.1f} с ({dt / len(samples) * 1000:.1f} мс/клип) ===")

    print("\nrecall по буквам (худшие):")
    rec = []
    for ci, ch in enumerate(ens_labels):
        m = true_ids == ci
        if m.sum() == 0:
            continue
        rec.append((ch, int(m.sum()), float(ok[m].mean()),
                    float(conf[m].mean())))
    rec.sort(key=lambda r: r[2])
    for ch, n, r, c in rec[:14]:
        print(f"  {ch:<2} {r:.2f}  n={n:<3} ср.уверенность {c:.2f}")

    pairs = collections.Counter()
    for t, p, o in zip(true_ids, pred_ids, ok):
        if not o and t >= 0:
            pairs[(ens_labels[t], ens_labels[p])] += 1
    print("\nтоп путаниц:")
    for (a, b), n in pairs.most_common(20):
        print(f"  {a} -> {b}: {n}")

    wrong_conf = [(float(conf[i]), ens_labels[true_ids[i]],
                   ens_labels[pred_ids[i]], samples[i][3], paths.get(samples[i][3], ""))
                  for i in range(len(samples))
                  if not ok[i] and true_ids[i] >= 0]
    wrong_conf.sort(reverse=True)
    print("\nуверенные ошибки (p > 0.9) — кандидаты в шумные метки:")
    shown = 0
    for p, t, pr, vid, path in wrong_conf:
        if p <= 0.9:
            break
        print(f"  {p:.2f}  {t} -> {pr}  {vid}  {os.path.basename(path)}")
        shown += 1
        if shown >= 15:
            break
    if shown == 0:
        print("  нет")

    return {
        "tag": tag, "n": len(samples), "acc": float(acc),
        "macro_f1": None,
        "recall": [{"letter": ch, "n": n, "recall": r, "conf": c}
                   for ch, n, r, c in rec],
        "confusions": [{"true": a, "pred": b, "n": n}
                       for (a, b), n in pairs.most_common(40)],
        "confident_errors": [{"p": p, "true": t, "pred": pr, "vid": vid,
                              "path": path} for p, t, pr, vid, path in wrong_conf
                             if p > 0.9][:50],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", action="append", default=None)
    ap.add_argument("--out", default=os.path.join(
        os.environ.get("TEMP", "."), "opencode", "letter_audit.json"))
    args = ap.parse_args()

    dirs = args.data_dir or DEFAULT_DIRS
    print("загрузка ансамбля:")
    groups, labels, n_frames = load_ensemble()
    print(f"  окно {n_frames}, весов суммарно "
          f"{sum(g[2] for g in groups):.2f}")

    report = {"dirs": dirs, "datasets": []}
    for path in dirs:
        if not os.path.isdir(path):
            print(f"\nпропуск {path}: нет каталога")
            continue
        res = audit_dir(path, groups, labels, n_frames, os.path.basename(path))
        if res:
            report["datasets"].append(res)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\nотчёт: {args.out}")


if __name__ == "__main__":
    sys.exit(main())
