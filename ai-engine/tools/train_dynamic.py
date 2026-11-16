# -*- coding: utf-8 -*-
"""Специализированный классификатор ДИНАМИЧЕСКИХ букв РЖЯ.

Динамические буквы (Д, Ё, З, Й, Ц, Щ, Ъ, Ь) определяются движением руки,
и в общей 33-классовой модели они путаются со статичными буквами. Здесь
учим отдельную модель только на 8 динамических классах — ей проще.

Запуск:
    python tools/train_dynamic.py
    python tools/train_dynamic.py --frames 80 --seeds 42,43,44

Сохраняет models/dynamic_model.pt (ансамбль + список классов + конфиг).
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

DYNAMIC = ["Д", "Ё", "З", "Й", "Ц", "Щ", "Ъ", "Ь"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Обучение модели динамических букв")
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    classes = list(DYNAMIC)
    label_to_dyn = {ch: i for i, ch in enumerate(classes)}

    rows, _all = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
    rows = [r for r in rows if r["label"] in label_to_dyn]
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print("динамические буквы:", ", ".join(classes))
    print(f"train {len(train_rows)} / test {len(test_rows)}")

    cache = {}
    train_samples, _ = tr.build_samples(train_rows, cache)
    test_samples, _ = tr.build_samples(test_rows, cache)
    train_samples = [(raw, label_to_dyn[r["label"]], r["user_id"], r["id"], r["dataset"])
                     for (raw, _l, _u, _i, _d), r in zip(train_samples, train_rows)]
    test_samples = [(raw, label_to_dyn[r["label"]], r["user_id"], r["id"], r["dataset"])
                    for (raw, _l, _u, _i, _d), r in zip(test_samples, test_rows)]

    # валидация: стратифицированно по классам
    rng = np.random.default_rng(42)
    by_cls = {}
    for s in train_samples:
        by_cls.setdefault(s[1], []).append(s)
    val_samples, fit_samples = [], []
    for cls, items in by_cls.items():
        rng.shuffle(items)
        k = max(1, int(round(len(items) * args.val_frac))) if len(items) > 1 else 0
        val_samples += items[:k]
        fit_samples += items[k:]
    print(f"fit {len(fit_samples)}, val {len(val_samples)}, test {len(test_samples)}")

    dl_val = torch.utils.data.DataLoader(tr.LetterDataset(val_samples, args.frames),
                                         batch_size=args.batch, shuffle=False)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    models, states, val_accs = [], [], []
    t0 = time.perf_counter()
    for seed in seeds:
        torch.manual_seed(seed)
        rng_s = np.random.default_rng(seed)
        ds = tr.LetterDataset(fit_samples, args.frames, rng=rng_s, augment=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True)
        model = lm.LetterNet(len(classes), in_dim=lf.FEATURE_DIM, hidden=args.hidden,
                             layers=args.layers, dropout=args.dropout).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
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
            v = tr.accuracy(model, dl_val, device)
            if v > best_val:
                best_val, bad = v, 0
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
            if bad >= 30:
                break
        model.load_state_dict(best_state)
        models.append(model)
        states.append(best_state)
        val_accs.append(best_val)
        print(f"  сид {seed}: val {best_val:.3f}")

    acc, cm, probs, preds, true, f1 = tr.evaluate(
        models, test_samples, device, len(classes), args.frames, args.batch, args.tta)
    print(f"\nдинамические буквы: test acc {acc:.3f} | macro F1 {f1:.3f}")
    for li, ch in enumerate(classes):
        m = true == li
        if m.sum():
            print(f"   {ch}: recall {float((preds[m]==li).mean()):.2f} ({int((preds[m]==li).sum())}/{int(m.sum())})")

    os.makedirs(tr.MODELS_DIR, exist_ok=True)
    out = os.path.join(tr.MODELS_DIR, "dynamic_model.pt")
    torch.save({
        "models": [{"state_dict": s} for s in states],
        "classes": classes,
        "config": {"frames": args.frames, "hidden": args.hidden, "layers": args.layers,
                   "dropout": args.dropout, "feature_dim": lf.FEATURE_DIM,
                   "seeds": seeds},
        "metrics": {"val_acc": float(np.mean(val_accs)), "test_acc": acc,
                    "macro_f1": f1, "per_letter": {
                        ch: float((preds[true == li] == li).mean())
                        for li, ch in enumerate(classes) if (true == li).sum()}},
    }, out)
    print("сохранено:", os.path.relpath(out, ROOT), "| признаков:", lf.FEATURE_DIM,
          "| окно:", args.frames)
    print("время обучения:", f"{time.perf_counter()-t0:.0f} с")


if __name__ == "__main__":
    main()
