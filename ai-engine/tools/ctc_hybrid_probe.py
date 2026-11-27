# -*- coding: utf-8 -*-
"""Гибрид: CTC находит пики-сегменты, ансамбль 11 сетей классифицирует каждый.

Сравниваем на одинаковых реальных потоках (2-4 клипа, паузы 2-4 кадра):
  * только CTC (peak_decode, th/refractory)
  * только сегментация CTC + классификация ансамблем (окно вокруг пика)

Запуск: python tools/ctc_hybrid_probe.py --n 200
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
import letter_model as lm  # noqa: E402
import pose_hands as ph  # noqa: E402
import train as tr  # noqa: E402
import train_ctc as C  # noqa: E402
import eval_ensemble as E  # noqa: E402

CKPT = os.path.join(ROOT, "models", "ctc_continuous.pt")


def load_ctc():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                     layers=cfg["layers"], n_classes=cfg["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_ensemble(labels):
    groups = []
    for name, filename, n_nets, weight in E.MODEL_FILES:
        models, glabels, cfg = E.load_group(filename, n_nets)
        if models and glabels == labels:
            groups.append((name, models, weight, cfg))
    return groups


def classify(raw, groups, n_frames):
    """Один клип -> (top1 label, prob) ансамблем, как в приложении."""
    x = lf.with_velocity(lf.resample(raw, n_frames))
    probs, wsum = None, 0.0
    with torch.inference_mode():
        for name, models, weight, _cfg in groups:
            xs = lf.to_hand_window(x) if name == "hand" else x
            xb = torch.from_numpy(np.ascontiguousarray(xs))[None]
            p = np.mean([torch.softmax(m(xb), 1)[0].cpu().numpy() for m in models], axis=0)
            probs = p * weight if probs is None else probs + p * weight
            wsum += weight
    probs /= wsum
    return int(probs.argmax()), float(probs.max()), probs


def build_stream(pool, keys, rng, max_gap=4):
    frames, ref = [], []
    for j, key in enumerate(keys):
        raw = pool[key][int(rng.integers(0, len(pool[key])))]
        frames.append(raw)
        ref.append(key)
        if j < len(keys) - 1:
            frames.append(np.repeat(raw[-1:], int(rng.integers(2, max_gap + 1)), axis=0))
    return np.concatenate(frames), ref


def onset_bounds(n_frames, peaks, i, min_w=16, lead=6, trail=6):
    """Пик стоит в начале буквы: сегмент от пика до начала следующей буквы."""
    t = 2 * peaks[i]
    a = max(0, t - lead)
    if i + 1 < len(peaks):
        b = 2 * peaks[i + 1] - trail
    else:
        b = min(n_frames, a + 64)
    b = max(b, a + min_w)
    return a, min(n_frames, b)


def peak_bounds(n_frames, peaks, i, min_w=12):
    """Границы сегмента i: от середины с предыдущим пиком до середины со следующим."""
    t = peaks[i]
    a = 2 * t - 8
    b = 2 * t + 8
    if i > 0:
        a = peaks[i - 1] * 2 + (t - peaks[i - 1])  # середина между пиками
    if i + 1 < len(peaks):
        b = t * 2 + (peaks[i + 1] - t)
    a, b = max(0, a), min(n_frames, b)
    if b - a < min_w:
        c = 2 * t
        a = max(0, min(c - min_w // 2, n_frames - min_w))
        b = min(n_frames, a + min_w)
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--th", type=float, default=0.5)
    ap.add_argument("--refractory", type=int, default=3)
    ap.add_argument("--left", type=int, default=10)
    ap.add_argument("--right", type=int, default=30)
    ap.add_argument("--mode", choices=["window", "segment", "onset"], default="segment")
    ap.add_argument("--ctc-weight", type=float, default=0.0)
    args = ap.parse_args()

    rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    test_samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
    pool = {}
    for raw, lab, *_ in test_samples:
        pool.setdefault(lab, []).append(raw)
    keys = sorted(pool, key=lambda k: lab_ids[k])
    print(f"букв в тесте: {len(keys)} | клипов: {len(test_samples)}")

    ctc, ckpt = load_ctc()
    cfg = ckpt["config"]
    blank = cfg["blank"]
    groups = load_ensemble(lab_ids)
    n_frames = groups[0][3]["frames"]
    print(f"ансамбль: {sum(len(m) for _, m, _, _ in groups)} сетей, окно {n_frames}")

    rng = np.random.default_rng(11)
    cers_ctc, cers_hyb, exact_ctc, exact_hyb = [], [], 0, 0
    peak_counts, ref_counts = [], []
    examples = []

    for _ in range(args.n):
        k = int(rng.integers(2, 5))
        picked = [keys[int(rng.integers(0, len(keys)))] for _ in range(k)]
        if len(set(picked)) < 2:
            continue
        raw, ref = build_stream(pool, picked, rng)
        x = lf.with_velocity(raw).astype(np.float32)
        with torch.inference_mode():
            logits = ctc(torch.from_numpy(x)[None])
            T = (len(x) + 1) // 2
            ids = C.peak_decode(logits, torch.tensor([T]), blank,
                                th=args.th, refractory=args.refractory)[0]
            peaks = C.peak_times(logits, torch.tensor([T]), blank,
                                 th=args.th, refractory=args.refractory)[0]

        text_ctc = "".join(lab_ids[i] for i in ids if i != cfg["space"])
        ctc_probs = torch.softmax(logits[0], -1)
        ref_text = "".join(lab_ids[i] for i in ref)
        cers_ctc.append(C.cer(text_ctc, ref_text))
        exact_ctc += text_ctc == ref_text

        # гибрид: окно вокруг каждого пика -> ансамбль
        out = []
        for i, t in enumerate(peaks):
            if args.mode == "segment":
                a, b = peak_bounds(len(raw), peaks, i)
            elif args.mode == "onset":
                a, b = onset_bounds(len(raw), peaks, i)
            else:
                center = 2 * t
                a, b = max(0, center - args.left), min(len(raw), center + args.right)
            if b - a < 8:
                continue
            lab, prob, p_ens = classify(raw[a:b], groups, n_frames)
            if args.ctc_weight > 0:
                pt = ctc_probs[t, :len(lab_ids)].numpy()
                pt = pt / max(float(pt.sum()), 1e-9)
                p_ens = (1 - args.ctc_weight) * p_ens + args.ctc_weight * pt
                lab = int(p_ens.argmax())
            out.append(lab_ids[lab])
        text_hyb = "".join(out)
        cers_hyb.append(C.cer(text_hyb, ref_text))
        exact_hyb += text_hyb == ref_text
        peak_counts.append(len(peaks))
        ref_counts.append(len(ref))
        if len(examples) < 6:
            examples.append((ref_text, text_ctc, text_hyb, len(peaks)))

    c1, c2 = np.array(cers_ctc), np.array(cers_hyb)
    print(f"\nпотоков: {len(c1)} | букв в эталоне: {sum(ref_counts)}")
    print(f"CTC только:   CER {c1.mean():.3f} | точных {exact_ctc / len(c1):.3f}")
    print(f"CTC+ансамбль: CER {c2.mean():.3f} | точных {exact_hyb / len(c2):.3f}")
    print(f"сегментов / букв: {sum(peak_counts)} / {sum(ref_counts)} "
          f"= {sum(peak_counts) / max(1, sum(ref_counts)):.2f}")
    print("\nпримеры (эталон | ctc | гибрид):")
    for ref_text, t1, t2, npk in examples:
        print(f"  {ref_text:<6} | {t1:<8} | {t2:<8} | пиков {npk}")


if __name__ == "__main__":
    sys.exit(main())
