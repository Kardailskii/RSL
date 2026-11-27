# -*- coding: utf-8 -*-
"""Диагностика CTC на реальных клипах: где именно ломается.

Что меряем:
  1. одиночная буква из реального клипа (реальная длительность) — точность;
  2. поток из 2-4 реальных клипов с реалистичными паузами — CER;
  3. длина: вставки против пропусков;
  4. ложные буквы на «тишине»;
  5. скорость на CPU (real-time factor).

Запуск: python tools/ctc_probe.py [--n 400]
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

CKPT = os.path.join(ROOT, "models", "ctc_continuous.pt")


def edit_ops(ref, hyp):
    """Операции редактирования: (subs, dels, ins)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j = n, m
    subs = dels = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                subs += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--th", type=float, default=0.5)
    ap.add_argument("--refractory", type=int, default=3)
    args = ap.parse_args()

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    vocab = ckpt["vocab"]
    blank = cfg["blank"]
    space_id = cfg["space"]

    model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                     layers=cfg["layers"], n_classes=cfg["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"CTC: {cfg['n_classes']} классов, in_dim {cfg['in_dim']}, "
          f"hidden {cfg['hidden']}, слоёв {cfg['layers']}")
    print(f"обучен на {cfg.get('n_train')} синтетических примерах, "
          f"CER в паспорте {ckpt['metrics'].get('cer'):.3f}\n")

    rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    test_rows = [r for r in rows if r["split"] == "test"]
    samples, _ = tr.build_samples(test_rows)
    print(f"реальных тестовых клипов: {len(samples)}")

    letters = sorted({lab for _, lab, *_ in samples})
    by_letter = collections.defaultdict(list)
    for raw, lab, *_ in samples:
        by_letter[lab].append(raw)

    rng = np.random.default_rng(11)

    def run(raw_list, gap):
        frames = []
        for i, raw in enumerate(raw_list):
            frames.append(raw)
            if i < len(raw_list) - 1:
                frames.append(np.repeat(raw[-1:], gap, axis=0))
        x = lf.with_velocity(np.concatenate(frames, axis=0)).astype(np.float32)
        with torch.inference_mode():
            logits = model(torch.from_numpy(x)[None])
        step = 2  # conv stride
        ids = C.peak_decode(logits, torch.tensor([(len(x) + 1) // step]),
                            blank, th=args.th, refractory=args.refractory)[0]
        return C.ids_to_text(ids, lab_ids, space_id)

    # --- 1. одиночные реальные клипы ---
    print("--- 1. одиночная буква (реальный клип, реальная длительность) ---")
    n = min(args.n, len(samples))
    picks = rng.choice(len(samples), size=n, replace=False)
    ok = 0
    per_letter = collections.defaultdict(lambda: [0, 0])
    confusions = collections.Counter()
    for k, i in enumerate(picks):
        raw, lab, *_ = samples[i]
        ref = lab_ids[lab]
        hyp = run([raw], 0)
        good = hyp.strip() == ref
        ok += good
        per_letter[ref][1] += 1
        per_letter[ref][0] += good
        if not good:
            confusions[(ref, hyp.strip() or "∅")] += 1
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{n} ... acc {ok / (k + 1):.3f}", flush=True)
    print(f"\nточность одиночной буквы: {ok / n:.3f} ({ok}/{n})")

    worst = sorted(((v[0] / v[1], k, v[0], v[1])
                    for k, v in per_letter.items() if v[1] >= 5))
    print("\nхудшие буквы (acc, n):")
    for acc, letter, a, t in worst[:12]:
        print(f"  {letter}  {acc:.2f} ({a}/{t})")
    print("\nчастые путаницы:")
    for (ref, hyp), cnt in confusions.most_common(12):
        print(f"  {ref} -> {hyp}: {cnt}")

    # --- 2. поток из 2-4 реальных клипов ---
    print("\n--- 2. поток 2-4 клипа, реальные паузы 2-4 кадра ---")
    cers, exact, lens = [], 0, []
    subs = dels = ins = 0
    for _ in range(min(args.n, 300)):
        k = int(rng.integers(2, 5))
        raw_list = []
        refs = []
        for _k in range(k):
            i = int(rng.integers(0, len(samples)))
            raw, lab, *_ = samples[i]
            raw_list.append(raw)
            refs.append(lab_ids[lab])
        ref = "".join(refs)
        hyp = run(raw_list, int(rng.integers(2, 5))).strip()
        cers.append(C.cer(hyp, ref))
        exact += hyp == ref
        lens.append((len(hyp), len(ref)))
        s, d, i_ = edit_ops(ref, hyp)
        subs += s
        dels += d
        ins += i_

    cers = np.array(cers)
    total_ref = sum(r for _, r in lens)
    print(f"CER: mean {cers.mean():.3f} | median {np.median(cers):.3f} | "
          f"точных {exact / len(cers):.3f}")
    print(f"ошибки: замены {subs}, пропуски {dels}, вставки {ins} "
          f"(на {total_ref} букв)")
    print(f"длина распознанного / эталона: "
          f"{sum(p for p, _ in lens) / max(total_ref, 1):.2f}")

    # --- 3. тишина ---
    print("\n--- 3. тишина (удержание позы, 120 кадров) ---")
    false_letters = 0
    for _ in range(100):
        i = int(rng.integers(0, len(samples)))
        raw, *_ = samples[i]
        silence = np.repeat(raw[-1:], 120, axis=0)
        x = lf.with_velocity(silence).astype(np.float32)
        with torch.inference_mode():
            logits = model(torch.from_numpy(x)[None])
        ids = C.peak_decode(logits, torch.tensor([60]), blank,
                            th=args.th, refractory=args.refractory)[0]
        txt = C.ids_to_text(ids, lab_ids, space_id).strip()
        if txt:
            false_letters += 1
    print(f"ложных букв на тишине: {false_letters}/100")

    # --- 4. скорость ---
    print("\n--- 4. скорость на CPU ---")
    raw = samples[0][0]
    x = lf.with_velocity(np.concatenate([raw] * 4, axis=0)).astype(np.float32)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(5):
            model(torch.from_numpy(x)[None])
    dt = (time.perf_counter() - t0) / 5
    frames = len(x)
    print(f"{frames} кадров за {dt * 1000:.0f} мс "
          f"({dt * 1000 / frames:.2f} мс/кадр, real-time factor "
          f"{dt / (frames / 30):.2f}x при 30 fps)")


if __name__ == "__main__":
    main()
