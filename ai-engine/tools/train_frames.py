# -*- coding: utf-8 -*-
"""Покадровая модель непрерывного дактиля (шаг 4-5).

В отличие от CTC (спайк на букву), здесь CE на КАЖДОМ кадре: пока рука
держит букву, модель обязана выдавать эту букву все кадры, а blank — только
на переходах между буквами и на тишине.

Данные: те же изолированные клипы букв, склеенные в последовательности.
Переход между буквами — линейная интерполяция последнего кадра первой буквы
в первый кадр второй (3-8 кадров, метка blank): настоящего движения, но без
противоречия «та же поза, другая метка».

Запуск:
    python tools/train_frames.py --epochs 30 --n-train 6000 --device cuda
Сохраняет models/frames_continuous.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import train as tr  # noqa: E402
import train_ctc as C  # noqa: E402

OUT = os.path.join(ROOT, "models", "frames_continuous.pt")
BLANK = 33
N_CLASSES = 34


def make_seq(pool, rng, augment=True):
    """Последовательность кадров + метка класса на каждый кадр."""
    keys = list(pool.keys())
    n_letters = int(rng.integers(1, 5))
    segs, labels, prev = [], [], None
    for _ in range(n_letters):
        lid = int(rng.choice(keys))
        pool_l = pool[lid]
        raw = pool_l[int(rng.integers(0, len(pool_l)))]
        n = int(C.letter_duration(rng))
        if augment:
            n = int(n * rng.uniform(0.8, 1.25))
        seg = lf.resample(raw, max(12, n), rng=rng)
        if augment:
            seg = lf.augment(seg, rng, noise=0.008, max_rot_deg=8,
                             max_scale=0.05, drop=0.02)
        seg = np.asarray(seg, np.float32)
        if prev is not None:
            gap = int(rng.integers(3, 9))
            w = np.linspace(0.0, 1.0, gap + 2)[1:-1, None].astype(np.float32)
            a, b = prev[-1:], seg[:1]
            segs.append(a * (1.0 - w) + b * w)
            labels.append(np.full(gap, BLANK, np.int64))
        segs.append(seg)
        labels.append(np.full(len(seg), lid, np.int64))
        prev = seg
    x = np.concatenate(segs)
    y = np.concatenate(labels)
    if augment and rng.random() < 0.10:      # временное маскирование
        m = int(rng.integers(3, 7))
        s = int(rng.integers(0, max(1, len(x) - m)))
        x[s:s + m] = 0.0
    return lf.with_velocity(x).astype(np.float32), y


def make_silence(rng, n_min=40, n_max=120):
    n = int(rng.integers(n_min, n_max))
    x = np.zeros((n, lf.FRAME_DIM), np.float32)
    return lf.with_velocity(x).astype(np.float32), np.full(n, BLANK, np.int64)


def label_steps(y, n_steps):
    """Метки на выходе модели (шаг = 2 кадра)."""
    out = np.full(n_steps, BLANK, np.int64)
    for t in range(n_steps):
        a = y[2 * t]
        b = y[2 * t + 1] if 2 * t + 1 < len(y) else a
        if a == b:
            out[t] = a
        else:
            out[t] = a if a != BLANK else b
    return out


def pad_batch(batch):
    xs, ys = zip(*batch)
    n = max(len(x) for x in xs)
    xb = np.zeros((len(xs), n, lf.FEATURE_DIM), np.float32)
    yb = np.full((len(xs), (n + 1) // 2), BLANK, np.int64)
    lens = np.zeros(len(xs), np.int32)
    for i, (x, y) in enumerate(zip(xs, ys)):
        xb[i, :len(x)] = x
        lens[i] = (len(x) + 1) // 2
        yhat = label_steps(y, (len(x) + 1) // 2)
        yb[i, :len(yhat)] = yhat
    return (torch.from_numpy(xb), torch.from_numpy(yb),
            torch.from_numpy(lens))


def frame_decode(pred, blank=BLANK):
    out, last = [], -1
    for k in pred:
        k = int(k)
        if k != last and k != blank:
            out.append(k)
        last = k
    return out


def ref_text(y, labels, blank=BLANK):
    out, last = [], -1
    for k in y:
        k = int(k)
        if k != last and k != blank:
            out.append(labels[k])
        last = k
    return "".join(out)


def eval_model(model, data, labels, device):
    model.eval()
    accs, cers, exact = [], [], 0
    with torch.inference_mode():
        for i in range(0, len(data), 16):
            chunk = data[i:i + 16]
            xb, yb, lens = pad_batch(chunk)
            logits = model(xb.to(device))
            pred = logits.argmax(-1).cpu().numpy()
            for j in range(len(chunk)):
                L = int(lens[j])
                ok = int((pred[j, :L] == yb[j, :L].numpy()).sum())
                accs.append(ok / max(1, L))
                ref = ref_text(chunk[j][1], labels)
                hyp = "".join(labels[k] for k in frame_decode(pred[j, :L]))
                cers.append(C.cer(hyp, ref))
                exact += hyp == ref
    return float(np.mean(accs)), float(np.mean(cers)), exact / max(1, len(data))


def pool_of(rows):
    samples, _ = tr.build_samples(rows)
    pool = {}
    for raw, lab, *_ in samples:
        pool.setdefault(lab, []).append(raw)
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    train_pool = pool_of(train_rows)
    test_pool = pool_of(test_rows)
    labels = [lab_ids[i] for i in sorted(train_pool)]
    print(f"букв в пуле: {len(train_pool)} | train клипов: "
          f"{sum(len(v) for v in train_pool.values())} | test: "
          f"{sum(len(v) for v in test_pool.values())}", flush=True)

    def gen(pool, n):
        out = []
        for _ in range(n):
            if rng.random() < 0.08:
                out.append(make_silence(rng))
            else:
                out.append(make_seq(pool, rng))
        return out

    t0 = time.time()
    train = gen(train_pool, args.n_train)
    val = gen(train_pool, args.n_test // 2)
    test = gen(test_pool, args.n_test)
    print(f"данные: train {len(train)} | val {len(val)} | test {len(test)} "
          f"({time.time() - t0:.0f} с)", flush=True)

    model = C.CTCNet(in_dim=lf.FEATURE_DIM, hidden=args.hidden,
                     layers=args.layers, n_classes=N_CLASSES).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss()

    best_acc, best_state, bad = 0.0, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        tot, seen = 0.0, 0
        for i in range(0, len(order), args.batch):
            batch = [train[k] for k in order[i:i + args.batch]]
            xb, yb, lens = pad_batch(batch)
            xb, yb = xb.to(args.device), yb.to(args.device)
            logits = model(xb)
            mask = torch.arange(yb.shape[1], device=yb.device)[None] < lens[:, None].to(yb.device)
            loss = lossf(logits[mask], yb[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * len(batch)
            seen += len(batch)
        sched.step()
        acc, cer, ex = eval_model(model, val, labels, args.device)
        print(f"  эпоха {ep:>2}: loss {tot / seen:.3f} | val frame-acc {acc:.3f} "
              f"| CER {cer:.3f} | точных {ex:.3f}", flush=True)
        if acc > best_acc:
            best_acc, bad = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  ранняя остановка на эпохе {ep}", flush=True)
                break

    model.load_state_dict(best_state)
    acc, cer, ex = eval_model(model, test, labels, args.device)
    print(f"\nИТОГ: val frame-acc {best_acc:.3f} | test frame-acc {acc:.3f} "
          f"| CER {cer:.3f} | точных {ex:.3f}", flush=True)

    torch.save({
        "state_dict": model.state_dict(),
        "labels": labels,
        "config": {"in_dim": lf.FEATURE_DIM, "hidden": args.hidden,
                   "layers": args.layers, "n_classes": N_CLASSES,
                   "blank": BLANK, "epochs": args.epochs,
                   "n_train": args.n_train},
        "metrics": {"frame_acc": acc, "cer": cer, "exact": ex},
    }, OUT)
    print(f"сохранено: {OUT}")


if __name__ == "__main__":
    sys.exit(main())
