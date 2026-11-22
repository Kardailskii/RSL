# -*- coding: utf-8 -*-
"""5-fold signer cross-validation для классификатора букв.

Зачем: один test-сплит из 4 исполнителей — это всего 126 клипов, оценка шумная
(±4%). Здесь каждый из 30 исполнителей по очереди попадает в отложенную группу,
и мы агрегируем предсказания по всем 660 клипам — это честная оценка
"на новых исполнителях" без утечки.

Запуск:
    python eval_cv.py                 # 5 фолдов
    python eval_cv.py --folds 5 --epochs 100

Пишет: docs/experiments.md, docs/confusion_matrix_cv.png
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

import letter_features as lf
import letter_model as lm
import train as tr

ROOT = os.path.dirname(os.path.abspath(__file__))


def stratified_val_split(samples, frac, rng):
    by_class = {}
    for s in samples:
        by_class.setdefault(s[1], []).append(s)
    fit, val = [], []
    for items in by_class.values():
        items = list(items)
        rng.shuffle(items)
        k = max(1, int(round(len(items) * frac))) if len(items) > 1 else 0
        val += items[:k]
        fit += items[k:]
    return fit, val


def train_one(fit_samples, val_samples, n_classes, args, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds_fit = tr.LetterDataset(fit_samples, args.frames, rng=np.random.default_rng(seed),
                              augment=True)
    dl = torch.utils.data.DataLoader(ds_fit, batch_size=args.batch, shuffle=True)
    dl_val = torch.utils.data.DataLoader(tr.LetterDataset(val_samples, args.frames),
                                         batch_size=args.batch, shuffle=False)
    model = lm.LetterNet(n_classes, hidden=args.hidden, layers=args.layers,
                         dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val, best_state, bad = -1.0, None, 0
    for _epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val_acc = tr.accuracy(model, dl_val, device)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, best_val


def main(argv=None):
    ap = argparse.ArgumentParser(description="Signer-CV для классификатора букв")
    ap.add_argument("--data-dir", default=tr.DATA_DIR)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)

    rows, _ = tr.load_datasets([args.data_dir])
    labels = lf.load_labels(args.data_dir)
    n_classes = len(labels)
    users = sorted({r["user_id"] for r in rows})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(users)
    folds = np.array_split(np.array(users), args.folds)

    cache = {}
    t_start = time.perf_counter()
    all_true, all_pred = [], []
    fold_accs = []
    for fold_i, test_users in enumerate(folds, 1):
        test_set = set(test_users)
        tr_rows = [r for r in rows if r["user_id"] not in test_set]
        te_rows = [r for r in rows if r["user_id"] in test_set]
        tr_samples, _ = tr.build_samples(tr_rows, cache)
        te_samples, _ = tr.build_samples(te_rows, cache)
        fit, val = stratified_val_split(tr_samples, 0.15, np.random.default_rng(args.seed + fold_i))

        model, best_val = train_one(fit, val, n_classes, args, device, args.seed + fold_i)
        acc, _cm, _probs, preds, true, f1 = tr.evaluate(
            model, te_samples, device, n_classes, args.frames, args.batch, tta=args.tta)
        fold_accs.append(acc)
        all_true.append(true)
        all_pred.append(preds)
        print(f"фолд {fold_i}/{args.folds}: test {len(te_samples)} клипов ({len(test_set)} чел.) | "
              f"val {best_val:.3f} | test acc {acc:.3f} | macro F1 {f1:.3f}")

    true = np.concatenate(all_true)
    pred = np.concatenate(all_pred)
    overall_acc = float((true == pred).mean())
    from sklearn.metrics import confusion_matrix, f1_score
    overall_f1 = f1_score(true, pred, average="macro", zero_division=0)
    cm = confusion_matrix(true, pred, labels=list(range(n_classes)))
    elapsed = time.perf_counter() - t_start

    print("\n=== ИТОГ 5-FOLD SIGNER CV ===")
    print(f"всего клипов: {len(true)}")
    print(f"общая точность: {overall_acc:.3f} | macro F1: {overall_f1:.3f}")
    print(f"по фолдам: {np.mean(fold_accs):.3f} ± {np.std(fold_accs):.3f} "
          f"({', '.join(f'{a:.2f}' for a in fold_accs)})")
    print(f"время: {elapsed:.0f} с")

    os.makedirs(tr.DOCS_DIR, exist_ok=True)
    tr.plot_confusion(cm, labels, os.path.join(tr.DOCS_DIR, "confusion_matrix_cv.png"))
    with open(os.path.join(tr.DOCS_DIR, "experiments.md"), "a", encoding="utf-8") as f:
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M')} | CV {args.folds}-fold signer | {args.frames} | "
                f"- | {overall_acc:.3f} | {overall_f1:.3f} | {elapsed:.0f} с |\n")
    print("матрица ошибок CV:", os.path.join("docs", "confusion_matrix_cv.png"))


if __name__ == "__main__":
    main()
