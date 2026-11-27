# -*- coding: utf-8 -*-
"""Честный замер покадровой модели на реальных клипах.

1) одиночная буква из test-сплита;
2) поток 2-4 буквы с интерполяцией перехода (как в обучении);
3) тишина (нулевые кадры) — ложные буквы;
4) скорость.

Запуск: python tools/frames_probe.py --n 400
"""
from __future__ import annotations

import argparse
import collections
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
import train_ctc as C  # noqa: E402
import train_frames as F  # noqa: E402

CKPT = os.path.join(ROOT, "models", "frames_continuous.pt")


def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                     layers=cfg["layers"], n_classes=cfg["n_classes"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def run(model, raw, device="cpu"):
    x = lf.with_velocity(raw).astype(np.float32)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x)[None].to(device))[0].cpu()
    steps = (len(x) + 1) // 2
    pred = logits[:steps].argmax(-1).numpy()
    return F.frame_decode(pred), logits[:steps]


def cer(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--letters", type=int, default=400)
    ap.add_argument("--streams", type=int, default=200)
    ap.add_argument("--silence", type=int, default=100)
    args = ap.parse_args()

    model, ck = load_model()
    labels = ck["labels"]
    blank = ck["config"]["blank"]
    print(f"покадровая модель: {ck['config']['n_classes']} классов | "
          f"метрики чекпоинта: {ck.get('metrics')}")

    rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    test, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
    pool = {}
    for raw, lab, *_ in test:
        pool.setdefault(lab, []).append(raw)

    rng = np.random.default_rng(11)
    t0 = time.time()
    hits = collections.Counter()
    total = collections.Counter()
    conf = collections.Counter()

    idx = rng.permutation(len(test))[:args.letters]
    for i in idx:
        raw, lab, *_ = test[i]
        ids, _ = run(model, raw)
        want = lab_ids[lab]
        total[want] += 1
        got = "".join(labels[k] for k in ids)
        if got == want:
            hits[want] += 1
    acc = sum(hits.values()) / max(1, sum(total.values()))
    print(f"\n--- 1. одиночная буква: {acc:.3f} "
          f"({sum(hits.values())}/{sum(total.values())}) ---")
    worst = sorted((hits[w] / total[w], w, total[w]) for w in total)[:8]
    print("  худшие:", ", ".join(f"{w} {a:.2f} ({n})" for a, w, n in worst))

    # 2) поток
    keys = [k for k in pool if pool[k]]
    cers, exact = [], 0
    errs = collections.Counter()
    for _ in range(args.streams):
        n = int(rng.integers(2, 5))
        parts, ref = [], []
        for k_i in range(n):
            lid = int(rng.choice(keys))
            raw = pool[lid][int(rng.integers(0, len(pool[lid])))]
            parts.append(raw)
            ref.append(lab_ids[lid])
        segs = []
        for j, raw in enumerate(parts):
            segs.append(raw)
            if j < len(parts) - 1:
                a, b = raw[-1], parts[j + 1][0]
                for t in rng.uniform(0.2, 0.8, size=int(rng.integers(3, 9))):
                    segs.append(((1 - t) * a + t * b)[None].astype(np.float32))
        x = np.concatenate(segs, axis=0)
        ids, _ = run(model, x)
        got = "".join(labels[k] for k in ids)
        want = "".join(ref)
        c = cer(got, want)
        cers.append(c)
        exact += got == want
        if c > 0:
            for a, b in zip(got.ljust(len(want)), want):
                if a != b:
                    errs[f"{a}→{b}"] += 1
    cers = np.array(cers)
    print(f"\n--- 2. поток 2-4 буквы: CER {cers.mean():.3f} | "
          f"median {np.median(cers):.3f} | точных {exact / args.streams:.3f} ---")
    print("  частые ошибки:", ", ".join(f"{k} {v}" for k, v in errs.most_common(8)))

    # 3) тишина
    false = 0
    for _ in range(args.silence):
        n = int(rng.integers(60, 160))
        x = np.zeros((n, lf.FRAME_DIM), np.float32)
        ids, _ = run(model, x)
        false += len(ids)
    print(f"\n--- 3. тишина: ложных букв {false}/{args.silence} ---")

    el = time.time() - t0
    print(f"\n--- 4. скорость: {el / max(1, args.letters + args.streams):.3f} с/запрос "
          f"(CPU, батч 1) ---")


if __name__ == "__main__":
    sys.exit(main())
