# -*- coding: utf-8 -*-
"""Обучение классификатора 24 слов на pose-токенах.

Данные: `data/slovo_words` (24 слова из WORDS.md, 479 клипов; у «идти» 19).
Модель: общий PoseEncoder + word-head (24 класса).

Режимы:
    python train_words.py --mode holdout          # 80/20 по исполнителям + val
    python train_words.py --mode folds            # 5-fold GroupKFold
    python train_words.py --mode holdout --final-all  # + модель на всех данных

Артефакты:
    models/word_pose_classifier.pt
    docs/word_metrics.json
    docs/word_confusion_matrix.png
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import pose_tokens as pt
from multi_task_model import PoseClassifier, save_checkpoint

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "slovo_words")
MODELS = os.path.join(ROOT, "models")
DOCS = os.path.join(ROOT, "docs")


def load_dataset():
    meta_path = os.path.join(DATA, "metadata.csv")
    labels_path = os.path.join(DATA, "labels_core.json")
    if not os.path.exists(meta_path):
        raise SystemExit("нет data/slovo_words/metadata.csv — сначала конвертер")
    with open(labels_path, encoding="utf-8") as f:
        raw = json.load(f)
    labels = [raw[str(i)] for i in range(len(raw))]
    rows = []
    for r in csv.DictReader(open(meta_path, encoding="utf-8")):
        y = int(r["label_id_core"])
        if y < 0:
            continue
        r["label_id_core"] = y
        r["path"] = os.path.join(ROOT, r["path"])
        r["T"] = int(float(r["T"]))
        r["width"] = int(float(r["width"]))
        r["height"] = int(float(r["height"]))
        rows.append(r)
    return rows, labels


class TorchDataset(Dataset):
    def __init__(self, rows, n_frames, train=False, seed=42):
        self.base = pt.PoseWordDataset(rows, None, n_frames=n_frames,
                                       train=train, seed=seed)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        hf, hm, bf, bm, y = self.base.get(i)
        return (torch.from_numpy(np.ascontiguousarray(hf)),
                torch.from_numpy(np.ascontiguousarray(hm)),
                torch.from_numpy(np.ascontiguousarray(bf)),
                torch.from_numpy(np.ascontiguousarray(bm)),
                torch.tensor(y, dtype=torch.long))


def split_by_users(rows, test_users, val_frac=0.15, seed=42):
    test_users = set(test_users)
    train_pool = sorted({r["user_id"] for r in rows} - test_users)
    rng = random.Random(seed)
    rng.shuffle(train_pool)
    n_val = max(1, round(len(train_pool) * val_frac))
    val_users = set(train_pool[:n_val])
    train_users = set(train_pool[n_val:])
    tr = [r for r in rows if r["user_id"] in train_users]
    va = [r for r in rows if r["user_id"] in val_users]
    te = [r for r in rows if r["user_id"] in test_users]
    return tr, va, te


def topk(logits, y, k=5):
    k = min(k, logits.shape[1])
    top = logits.topk(k, dim=1).indices
    hit1 = (top[:, 0] == y).sum().item()
    hitk = (top == y.unsqueeze(1)).any(dim=1).sum().item()
    return hit1, hitk


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n = n1 = nk = 0
    ys, ps = [], []
    for hf, hm, bf, bm, y in loader:
        hf, hm, bf, bm = (x.to(device, non_blocking=True) for x in (hf, hm, bf, bm))
        y = y.to(device, non_blocking=True)
        logits = model(hf, hm, bf, bm)
        h1, hk = topk(logits, y, 5)
        n1 += h1
        nk += hk
        n += y.numel()
        ys.extend(y.cpu().tolist())
        ps.extend(logits.argmax(dim=1).cpu().tolist())
    return (n1 / max(n, 1), nk / max(n, 1), n, ys, ps)


def train_one(args, train_rows, val_rows, labels, out_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"устройство: {device} | train {len(train_rows)} / val {len(val_rows)}")
    ds_tr = TorchDataset(train_rows, args.frames, train=True, seed=args.seed)
    ds_va = TorchDataset(val_rows, args.frames, train=False, seed=args.seed)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                       num_workers=0, pin_memory=device.type == "cuda")
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False,
                       num_workers=0, pin_memory=device.type == "cuda")

    cfg = {"d_model": args.d_model, "layers": args.layers, "heads": args.heads,
           "dropout": args.dropout, "max_frames": 128}
    model = PoseClassifier(len(labels), **cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best = -1.0
    best_state = None
    best_epoch = 0
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        total = 0.0
        for hf, hm, bf, bm, y in dl_tr:
            hf, hm, bf, bm = (x.to(device, non_blocking=True) for x in (hf, hm, bf, bm))
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(hf, hm, bf, bm)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                logits = model(hf, hm, bf, bm)
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()
            total += float(loss.detach()) * y.numel()
        sched.step()
        va1, va5, nv, _, _ = evaluate(model, dl_va, device)
        tr_loss = total / max(len(ds_tr), 1)
        if va1 > best:
            best, best_epoch = va1, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        if epoch == 1 or epoch % 5 == 0 or bad == 0:
            print(f"  epoch {epoch:3d} | loss {tr_loss:.3f} | "
                  f"val top1 {va1:.3f} top5 {va5:.3f} | {time.perf_counter()-t0:.1f}s")
        if bad >= args.patience:
            print(f"  early stop на epoch {epoch}, лучший {best_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        save_checkpoint(out_path, model, labels, cfg)
        print("сохранено:", out_path)
    return model, device, best_epoch, best


def report(test_rows, labels, model, device, tag, out_json, n_frames=96, plot=True):
    ds = TorchDataset(test_rows, n_frames, train=False)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    top1, top5, n, ys, ps = evaluate(model, dl, device)
    print(f"\n{tag}: top1 {top1:.3f} | top5 {top5:.3f} | clips {n}")
    from collections import Counter
    cnt = Counter(ys)
    recalls = []
    for i, ch in enumerate(labels):
        if cnt[i]:
            r = sum(1 for y, p in zip(ys, ps) if y == i and p == i) / cnt[i]
            recalls.append((r, ch, cnt[i]))
    for r, ch, c in sorted(recalls):
        print(f"   {ch}: {r:.2f} ({c})")
    data = {"tag": tag, "top1": top1, "top5": top5, "clips": n,
            "labels": labels,
            "recalls": [{"label": ch, "recall": r, "n": c} for r, ch, c in recalls]}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(ys, ps, labels=list(range(len(labels))))
            fig, ax = plt.subplots(figsize=(12, 12))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90)
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
            ax.set_xlabel("pred"); ax.set_ylabel("true"); ax.set_title(tag)
            fig.tight_layout()
            path = os.path.join(DOCS, "word_confusion_matrix.png")
            fig.savefig(path, dpi=120)
            plt.close(fig)
            print("матрица ошибок:", path)
        except Exception as exc:  # noqa: BLE001
            print("[!] матрица не сохранена:", exc)
    return top1, top5


def main(argv=None):
    ap = argparse.ArgumentParser(description="Обучение 24 слов на pose-токенах")
    ap.add_argument("--mode", choices=("holdout", "folds"), default="holdout")
    ap.add_argument("--fold", type=int, default=None,
                    help="Для mode=folds: только один фолд (по умолчанию все)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final-all", action="store_true",
                    help="после holdout дообучить на всех данных и сохранить как production")
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    rows, labels = load_dataset()
    print(f"клипов: {len(rows)} | классов: {len(labels)}")
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(DOCS, exist_ok=True)

    if args.mode == "holdout":
        with open(os.path.join(DATA, "split_signers.json"), encoding="utf-8") as f:
            test_users = json.load(f)["test_users"]
        tr, va, te = split_by_users(rows, test_users, val_frac=0.15, seed=42)
        print(f"holdout: train {len(tr)} / val {len(va)} / test {len(te)}")
        out = os.path.join(MODELS, "word_pose_classifier_holdout.pt")
        model, device, best_epoch, _ = train_one(args, tr, va, labels, out)
        report(te, labels, model, device, "holdout",
               os.path.join(DOCS, "word_metrics.json"), n_frames=args.frames)
        if args.final_all:
            # финальная модель: все клипы, последний holdout-test как val
            _, _, _, _ = train_one(args, rows, te, labels,
                                   os.path.join(MODELS, "word_pose_classifier.pt"))
            print("production-модель сохранена: models/word_pose_classifier.pt")
    else:
        folds = json.load(open(os.path.join(DATA, "folds.json"), encoding="utf-8"))["folds"]
        res = []
        for f in folds:
            fold = f["fold"]
            if args.fold is not None and args.fold != fold:
                continue
            tr, va, te = split_by_users(rows, f["test_users"],
                                        val_frac=0.15, seed=42 + fold)
            print(f"\n=== fold {fold}: train {len(tr)} / val {len(va)} / test {len(te)} ===")
            model, device, best_epoch, _ = train_one(args, tr, va, labels, None)
            top1, top5 = report(te, labels, model, device, f"fold {fold}",
                                os.path.join(DOCS, f"word_metrics_fold{fold}.json"),
                                n_frames=args.frames, plot=False)
            res.append((fold, top1, top5, len(te)))
        print("\n=== итог folds ===")
        for r in res:
            print(f"  fold {r[0]}: top1 {r[1]:.3f} top5 {r[2]:.3f} n={r[3]}")
        if res:
            print(f"  mean top1 {np.mean([r[1] for r in res]):.3f} | "
                  f"top5 {np.mean([r[2] for r in res]):.3f}")


if __name__ == "__main__":
    main()
