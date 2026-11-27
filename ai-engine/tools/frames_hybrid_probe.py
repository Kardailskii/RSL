# -*- coding: utf-8 -*-
"""Гибрид: покадровая модель держит буквы -> её сегменты классифицирует ансамбль.

Потоки те же, что в ctc_hybrid_probe (2-4 реальных клипа, паузы 2-4 кадра),
поэтому CER сравним напрямую: CTC-гибрид = 0.201.

Запуск: python tools/frames_hybrid_probe.py --n 200
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import train as tr  # noqa: E402
import train_ctc as C  # noqa: E402
import train_frames as F  # noqa: E402
import ctc_hybrid_probe as H  # noqa: E402

CKPT = os.path.join(ROOT, "models", "frames_continuous.pt")


def load_frames():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                     layers=cfg["layers"], n_classes=cfg["n_classes"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def segments(logits, blank, min_run=2):
    """Непрерывные куски не-blank -> [(начальный_шаг, конечный_шаг)]."""
    pred = logits.argmax(-1).numpy()
    out, start, last = [], None, -1
    for t, k in enumerate(pred):
        if k == blank:
            if start is not None and t - start >= min_run:
                out.append((start, t - 1))
            start = None
        else:
            if start is None:
                start = t
        last = k
    if start is not None and len(pred) - start >= min_run:
        out.append((start, len(pred) - 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-run", type=int, default=2)
    ap.add_argument("--margin", type=int, default=6)
    args = ap.parse_args()

    model, ck = load_frames()
    labels = ck["labels"]
    blank = ck["config"]["blank"]
    groups = H.load_ensemble(labels)
    print(f"покадровая: 34 класса | ансамбль: "
          f"{sum(len(g[1]) for g in groups)} сетей")

    rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    test_samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
    pool = {}
    for raw, lab, *_ in test_samples:
        pool.setdefault(lab, []).append(raw)
    keys = sorted(pool)

    rng = np.random.default_rng(5)
    cers_f, cers_h, exact_f, exact_h = [], [], 0, 0
    n_seg, n_letters = 0, 0
    examples = []
    for _ in range(args.n):
        n = int(rng.integers(2, 5))
        ks = [int(rng.choice(keys)) for _ in range(n)]
        x, ref_ids = H.build_stream(pool, ks, rng)
        y = lf.with_velocity(x).astype(np.float32)
        with torch.inference_mode():
            logits = model(torch.from_numpy(y)[None])[0]
        steps = (len(y) + 1) // 2
        logits = logits[:steps]

        f_ids = F.frame_decode(logits.argmax(-1).numpy())
        f_text = "".join(labels[k] for k in f_ids)
        want = "".join(lab_ids[k] for k in ref_ids)

        segs = segments(logits, blank, args.min_run)
        h_ids = []
        for a, b in segs:
            fa = max(0, 2 * a - args.margin)
            fb = min(len(x), 2 * b + 2 + args.margin)
            if fb - fa < 12:
                continue
            top1, _p, _pr = H.classify(x[fa:fb], groups, 64)
            h_ids.append(top1)
        h_text = "".join(labels[k] for k in h_ids)

        cf = H_cer(f_text, want)
        ch = H_cer(h_text, want)
        cers_f.append(cf)
        cers_h.append(ch)
        exact_f += f_text == want
        exact_h += h_text == want
        n_seg += len(segs)
        n_letters += len(ref_ids)
        if len(examples) < 6 and h_text != want:
            examples.append((want, f_text, h_text, len(segs), len(ref_ids)))

    cers_f, cers_h = np.array(cers_f), np.array(cers_h)
    print(f"\nпотоков: {args.n} | букв: {n_letters} | сегментов: {n_seg} "
          f"({n_seg / max(1, n_letters):.2f} на букву)")
    print(f"  только покадровая: CER {cers_f.mean():.3f} | точных {exact_f / args.n:.3f}")
    print(f"  сегменты + ансамбль: CER {cers_h.mean():.3f} | точных {exact_h / args.n:.3f}")
    print("\nпримеры (эталон | покадровая | гибрид | сегм/букв):")
    for want, f_text, h_text, s, l in examples:
        print(f"  {want} | {f_text} | {h_text} | {s}/{l}")


def H_cer(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(b))


if __name__ == "__main__":
    sys.exit(main())
