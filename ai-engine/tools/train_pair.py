# -*- coding: utf-8 -*-
"""Бинарный уточнитель для пары похожих букв (по умолчанию Ш/Щ).

Когда основная 33-классовая модель колеблется между двумя буквами пары,
этот маленький бинарный классификатор решает, какая из них.

Запуск:
    python tools/train_pair.py --classes "Ш,Щ"
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import letter_features as lf  # noqa: E402
import letter_model as lm  # noqa: E402
import train as tr  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="Бинарный уточнитель пары букв")
    ap.add_argument("--classes", default="Ш,Щ", help="две буквы через запятую")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    classes = [c.strip() for c in args.classes.split(",")]
    if len(classes) != 2:
        raise SystemExit("нужно ровно две буквы: --classes \"Ш,Щ\"")
    label_to_bin = {classes[0]: 0, classes[1]: 1}

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    rows, all_labels = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    rows = [r for r in rows if r["label"] in label_to_bin]
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"пара {classes}: train {len(train_rows)} / test {len(test_rows)}")

    cache = {}
    train_samples, _ = tr.build_samples(train_rows, cache)
    test_samples, _ = tr.build_samples(test_rows, cache)
    train_samples = [(raw, label_to_bin[r["label"]], r["user_id"], r["id"], r["dataset"])
                     for (raw, _lbl, _u, _i, _d), r in zip(train_samples, train_rows)]
    test_samples = [(raw, label_to_bin[r["label"]], r["user_id"], r["id"], r["dataset"])
                    for (raw, _lbl, _u, _i, _d), r in zip(test_samples, test_rows)]

    rng = np.random.default_rng(42)
    by_cls = {}
    for s in train_samples:
        by_cls.setdefault(s[1], []).append(s)
    val_samples, fit_samples = [], []
    for cls, items in by_cls.items():
        rng.shuffle(items)
        k = max(1, int(round(len(items) * args.val_frac)))
        val_samples += items[:k]
        fit_samples += items[k:]
    print(f"fit {len(fit_samples)}, val {len(val_samples)}, test {len(test_samples)}")

    dl_val = torch.utils.data.DataLoader(tr.LetterDataset(val_samples, args.frames),
                                         batch_size=args.batch, shuffle=False)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    models, states = [], []
    t0 = time.perf_counter()
    for seed in seeds:
        torch.manual_seed(seed)
        rng_s = np.random.default_rng(seed)
        ds = tr.LetterDataset(fit_samples, args.frames, rng=rng_s, augment=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True)
        model = lm.PairNet(in_dim=lf.FEATURE_DIM, hidden=args.hidden).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.03)
        best_val, best_state, bad = -1.0, None, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, y in dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for x, y in dl_val:
                    x, y = x.to(device), y.to(device)
                    correct += int((model(x).argmax(1) == y).sum())
                    total += len(y)
            v = correct / max(total, 1)
            if v > best_val:
                best_val, bad, best_state = v, 0, {k: t.detach().cpu().clone()
                                                   for k, t in model.state_dict().items()}
            else:
                bad += 1
            if bad > 25:
                break
        model.load_state_dict(best_state)
        models.append(model)
        states.append(best_state)
        print(f"  сид {seed}: val {best_val:.3f}")

    # оценка бинарного уточнителя на отложенных
    def pair_acc(model_list):
        correct = total = 0
        with torch.no_grad():
            for i in range(0, len(test_samples), args.batch):
                chunk = test_samples[i:i + args.batch]
                xs = np.stack([lf.with_velocity(lf.resample(raw, args.frames))
                               for raw, *_ in chunk])
                probs = np.mean([torch.softmax(m(torch.from_numpy(xs.astype(np.float32)
                                                                  ).to(device)), dim=1
                                               ).cpu().numpy() for m in model_list], axis=0)
                pred = probs.argmax(axis=1)
                y = np.array([s[1] for s in chunk])
                correct += int((pred == y).sum())
                total += len(y)
        return correct / max(total, 1)

    acc = pair_acc(models)
    print(f"бинарный уточнитель {classes}: точность на тесте {acc:.3f}")

    os.makedirs(tr.MODELS_DIR, exist_ok=True)
    out = os.path.join(tr.MODELS_DIR, f"pair_{classes[0]}{classes[1]}.pt")
    torch.save({
        "models": [{"state_dict": s} for s in states],
        "classes": classes,
        "config": {"frames": args.frames, "hidden": args.hidden, "layers": 1,
                   "dropout": 0.2, "feature_dim": lf.FEATURE_DIM, "seeds": seeds},
        "metrics": {"pair_acc": acc, "train": time.perf_counter() - t0},
    }, out)
    print("сохранено:", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
