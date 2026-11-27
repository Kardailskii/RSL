# -*- coding: utf-8 -*-
"""Сравнение базового ансамбля и специалиста Щ/Ш/Ж на одном и том же тесте.

Стратегии:
  base      — 11 сетей, как в приложении;
  spec      — только специалист (для справки);
  routed    — специалист подключается, когда базовый ансамбль колеблется
              внутри группы {Щ, Ш, Ж}: p = (1-w)*base + w*spec.

Запуск: python tools/eval_specialist.py --n 60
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
import train as tr  # noqa: E402
import letter_audit as A  # noqa: E402

SPEC = os.path.join(ROOT, "models", "confusable_ssh.pt")
GROUP = ("Щ", "Ш", "Ж")


def base_probs(groups, labels, n_frames, raw):
    x = lf.with_velocity(lf.resample(raw, n_frames))
    out, wsum = np.zeros(len(labels), np.float64), 0.0
    with torch.inference_mode():
        for name, models, weight, cfg in groups:
            xs = lf.to_hand_window(x) if name == "hand" else x
            xb = torch.from_numpy(np.ascontiguousarray(xs[None])).float()
            p = np.mean([torch.softmax(m(xb), -1)[0].numpy() for m in models], axis=0)
            out += p * weight
            wsum += weight
    return out / max(wsum, 1e-9)


def spec_probs(models, raw, n_frames):
    x = lf.with_velocity(lf.resample(raw, n_frames))
    xb = torch.from_numpy(np.ascontiguousarray(x[None])).float()
    with torch.inference_mode():
        p = np.mean([torch.softmax(m(xb), -1)[0].numpy() for m in models], axis=0)
    return p


def run(dataset_dir, groups, labels, n_frames, spec_models, spec_labels, w, gate):
    rows, ds_labels = tr.load_datasets([dataset_dir])
    test = [r for r in rows if r["split"] == "test"]
    samples, _ = tr.build_samples(test)
    gidx = [labels.index(ch) for ch in GROUP if ch in labels]
    sidx = [labels.index(ch) for ch in spec_labels]
    base_ok = routed_ok = spec_only_ok = 0
    n = 0
    per = {ch: [0, 0, 0] for ch in GROUP}  # base, routed, всего
    changed = []
    for raw, y, _u, vid, _ds in samples:
        ch = ds_labels[int(y)]
        if ch not in labels:
            continue
        want = labels.index(ch)
        pb = base_probs(groups, labels, n_frames, raw)
        ps = spec_probs(spec_models, raw, n_frames)
        pr = pb.copy()
        if ch in GROUP or pb[gidx].sum() >= gate:
            for j, gi in enumerate(sidx):
                pr[gi] = (1 - w) * pb[gi] + w * ps[j]
            pr /= pr.sum()
        b, r = int(pb.argmax()), int(pr.argmax())
        s = sidx[int(ps.argmax())] if ch in GROUP else -1
        base_ok += b == want
        routed_ok += r == want
        spec_only_ok += s == want
        if ch in GROUP:
            per[ch][0] += b == want
            per[ch][1] += r == want
            per[ch][2] += 1
        if b != r:
            changed.append((ch, labels[b], labels[r], f"{pb[b]:.2f}", f"{pr[r]:.2f}"))
        n += 1
    print(f"\n{os.path.basename(dataset_dir)}: {n} клипов")
    print(f"  base   acc {base_ok / max(1, n):.3f}")
    print(f"  routed acc {routed_ok / max(1, n):.3f}  (w={w}, gate={gate})")
    if any(v[2] for v in per.values()):
        print(f"  specialist-only acc {spec_only_ok / max(1, n):.3f}")
    for ch, (b, r, tot) in per.items():
        if tot:
            print(f"    {ch}: base {b}/{tot} -> routed {r}/{tot}")
    if changed:
        print("  изменившиеся ответы:")
        for c in changed[:12]:
            print(f"    {c[0]}: {c[1]} ({c[3]}) -> {c[2]} ({c[4]})")
    return base_ok, routed_ok, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--gate", type=float, default=0.0,
                    help="подключать специалиста, если сумма p(Щ,Ш,Ж) >= gate")
    args = ap.parse_args()

    groups, labels, n_frames = A.load_ensemble()
    spec_models, spec_labels, _cfg = lm.load_letter_model(SPEC, "cpu")
    print(f"ансамбль: {sum(len(g[1]) for g in groups)} сетей | "
          f"специалист: {len(spec_models)} сетей, классы {spec_labels}")

    for d in (os.path.join(ROOT, "data", "confusable"),
              os.path.join(ROOT, "data", "bukva_dactyl_canon"),
              os.path.join(ROOT, "data", "slovo_dactyl")):
        if os.path.isdir(d):
            run(d, groups, labels, n_frames, spec_models, spec_labels,
                args.w, args.gate)


if __name__ == "__main__":
    sys.exit(main())
