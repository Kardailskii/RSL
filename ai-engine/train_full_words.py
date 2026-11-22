# -*- coding: utf-8 -*-
"""Word-модель с body/face и коэффициентом body (первый шаг к unified).

Данные: data/slovo_words_full (hands + body + face).
Модель: UnifiedPoseModel, используется word-head; task=0.
Цель: проверить body_coef_word на словах и получить checkpoint с body/face.

Запуск:
    python train_full_words.py --body-coef-word 0.5 --epochs 80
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import pose_tokens as pt
from multi_task_model import UnifiedPoseModel

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "slovo_words_full")
MODELS = os.path.join(ROOT, "models")
DOCS = os.path.join(ROOT, "docs")


def load_dataset(all_words=False):
    labels_name = "labels_all.json" if all_words else "labels_core.json"
    label_field = "label_id_all" if all_words else "label_id_core"
    with open(os.path.join(DATA, labels_name), encoding="utf-8") as f:
        raw = json.load(f)
    labels = [raw[str(i)] for i in range(len(raw))]
    rows = []
    for r in csv.DictReader(open(os.path.join(DATA, "metadata.csv"), encoding="utf-8")):
        y = int(r[label_field])
        if y < 0:
            continue
        r["label_id_core"] = y
        r["path"] = os.path.join(ROOT, r["path"])
        r["width"] = int(float(r["width"]))
        r["height"] = int(float(r["height"]))
        r["task"] = 0
        rows.append(r)
    return rows, labels


class ArcFaceHead(nn.Module):
    """CosFace/ArcFace-голова для 967 классов и малого числа клипов."""

    def __init__(self, in_dim, n_classes, scale=30.0, margin=0.25):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, in_dim) * 0.01)
        self.scale = float(scale)
        self.margin = float(margin)

    def forward(self, x, labels=None):
        cos = F.linear(F.normalize(x, dim=1), F.normalize(self.weight, dim=1))
        if labels is None:
            return cos * self.scale
        onehot = F.one_hot(labels, num_classes=self.weight.shape[0]).float()
        return (cos - onehot * self.margin) * self.scale


class TorchFullDataset(Dataset):
    def __init__(self, rows, n_frames=96, train=False, seed=42,
                 body_dropout=0.25, face_dropout=0.25):
        self.base = pt.PoseFullDataset(
            rows, n_frames=n_frames, train=train, seed=seed,
            body_dropout=body_dropout, face_dropout=face_dropout)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        hf, hm, bf, bm, ff, fm, y, task = self.base.get(i)
        return (torch.from_numpy(np.ascontiguousarray(hf)),
                torch.from_numpy(np.ascontiguousarray(hm)),
                torch.from_numpy(np.ascontiguousarray(bf)),
                torch.from_numpy(np.ascontiguousarray(bm)),
                torch.from_numpy(np.ascontiguousarray(ff)),
                torch.from_numpy(np.ascontiguousarray(fm)),
                torch.tensor(y, dtype=torch.long),
                torch.tensor(task, dtype=torch.long))


def split_by_users(rows, test_users, val_frac=0.15, seed=42):
    """Test — signer-disjoint; val — стратифицированные клипы из train."""
    test_users = set(test_users)
    pool = [r for r in rows if r["user_id"] not in test_users]
    te = [r for r in rows if r["user_id"] in test_users]
    by_label = {}
    for r in pool:
        by_label.setdefault(r["label"], []).append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for label, items in by_label.items():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_frac)) if len(items) > 1 else 0
        va.extend(items[:n_val])
        tr.extend(items[n_val:])
    return tr, va, te


def split_all_rows(rows, val_frac=0.1, seed=42):
    """Pretraining на всех клипах: случайный стратифицированный val."""
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for items in by_label.values():
        rng.shuffle(items)
        n = max(1, round(len(items) * val_frac)) if len(items) > 1 else 0
        va.extend(items[:n])
        tr.extend(items[n:])
    return tr, va, []


def topk(logits, y, k=5):
    k = min(k, logits.shape[1])
    top = logits.topk(k, dim=1).indices
    return (top[:, 0] == y).sum().item(), (top == y.unsqueeze(1)).any(1).sum().item()


def forward_word(model, batch, device, arcface=False):
    hf, hm, bf, bm, ff, fm, y, task = (x.to(device, non_blocking=True) for x in batch)
    if not arcface:
        out = model(hf, hm, bf, bm, ff, fm, task)
        return out["word"], y
    frame, fmask = model.encoder(hf, hm, bf, bm, ff, fm, task)
    p = model._pool(frame, fmask)
    p = model.word_adapter(p)
    return model.word_head(p, y), y


@torch.no_grad()
def evaluate(model, loader, device, arcface=False):
    model.eval()
    n = n1 = nk = 0
    ys, ps = [], []
    for batch in loader:
        logits, y = forward_word(model, batch, device, arcface=arcface)
        h1, hk = topk(logits, y, 5)
        n1 += h1
        nk += hk
        n += y.numel()
        ys.extend(y.cpu().tolist())
        ps.extend(logits.argmax(1).cpu().tolist())
    return n1 / max(n, 1), nk / max(n, 1), n, ys, ps


def train_one(args, tr, va, labels, out_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"устройство {device} | train {len(tr)} / val {len(va)} | "
          f"body_coef_word={args.body_coef_word}")
    ds_tr = TorchFullDataset(tr, args.frames, True, args.seed,
                             args.body_dropout, args.face_dropout)
    ds_va = TorchFullDataset(va, args.frames, False, args.seed, 0, 0)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=0)
    cfg = {"d_model": args.d_model, "layers": args.layers, "heads": args.heads,
           "dropout": args.dropout, "max_frames": 128,
           "body_coef_word": args.body_coef_word,
           "body_coef_letter": 1.0, "face_coef": args.face_coef}
    model = UnifiedPoseModel(len(labels), 33, **cfg).to(device)
    if getattr(args, "arcface", False):
        model.word_head = ArcFaceHead(args.d_model * 2, len(labels)).to(device)
    if getattr(args, "arcface", False):
        print("word-head: ArcFace/CosFace")
    if getattr(args, "resume", False) and out_path and os.path.exists(out_path):
        ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print("resume:", out_path, "epoch", ckpt.get("epoch"),
              "val", ckpt.get("val_top1"))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    best, best_state, bad, best_epoch = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        total = 0.0
        for batch in dl_tr:
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits, y = forward_word(model, batch, device,
                                             arcface=args.arcface)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                logits, y = forward_word(model, batch, device,
                                         arcface=args.arcface)
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()
            total += float(loss.detach()) * y.numel()
        sched.step()
        va1, va5, nv, _, _ = evaluate(model, dl_va, device,
                                      arcface=args.arcface)
        if va1 > best:
            best, best_epoch = va1, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
            if out_path:
                torch.save({"state_dict": model.state_dict(), "labels": labels,
                            "config": cfg, "arch": "unified",
                            "epoch": epoch, "val_top1": va1}, out_path)
        else:
            bad += 1
        if epoch == 1 or epoch % 5 == 0 or bad == 0:
            print(f"  epoch {epoch:3d} | loss {total/max(len(ds_tr),1):.3f} | "
                  f"val top1 {va1:.3f} top5 {va5:.3f} | "
                  f"{time.perf_counter()-t0:.1f}s")
        if bad >= args.patience:
            print("  early stop, лучший epoch", best_epoch)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "labels": labels,
                "config": cfg, "arch": "unified",
                "arcface": bool(getattr(args, "arcface", False))}, out_path)
    print("сохранено:", out_path)
    return model, device, best_epoch


def report(model, te, labels, device, args, tag, per_class=True):
    ds = TorchFullDataset(te, args.frames, False)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False)
    top1, top5, n, ys, ps = evaluate(model, dl, device,
                                     arcface=args.arcface)
    print(f"\n{tag}: top1 {top1:.3f} top5 {top5:.3f} n={n}")
    data = {"tag": tag, "top1": top1, "top5": top5, "clips": n,
            "body_coef_word": args.body_coef_word,
            "face_coef": args.face_coef,
            "labels": labels,
            "recalls": []}
    if per_class:
        from collections import Counter
        cnt = Counter(ys)
        for i, ch in enumerate(labels):
            if cnt[i]:
                r = sum(1 for y, p in zip(ys, ps) if y == i and p == i) / cnt[i]
                data["recalls"].append({"label": ch, "recall": r, "n": cnt[i]})
                print(f"   {ch}: {r:.2f} ({cnt[i]})")
    out = os.path.join(DOCS, f"word_body_metrics_{args.body_coef_word:.2f}"
                              f"_{'all' if args.all_words else 'core'}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return top1, top5


def main(argv=None):
    global DATA
    ap = argparse.ArgumentParser()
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
    ap.add_argument("--body-coef-word", type=float, default=0.5)
    ap.add_argument("--face-coef", type=float, default=1.0)
    ap.add_argument("--body-dropout", type=float, default=0.25)
    ap.add_argument("--face-dropout", type=float, default=0.25)
    ap.add_argument("--data", default=DATA,
                    help="каталог word-датасета (slovo_words_full или combo)")
    ap.add_argument("--all-words", action="store_true",
                    help="pretraining на всех 967 словах (labels_all.json)")
    ap.add_argument("--pretrain-all", action="store_true",
                    help="использовать все клипы (без signer holdout) для pretraining")
    ap.add_argument("--arcface", action="store_true",
                    help="CosFace/ArcFace word-head вместо CE")
    ap.add_argument("--resume", action="store_true",
                    help="продолжить с out-чекпоинта")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    DATA = os.path.abspath(args.data)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rows, labels = load_dataset(args.all_words)
    if args.pretrain_all:
        tr, va, te = split_all_rows(rows, 0.1, 42)
        print("pretrain-all: все клипы, val 10%")
    else:
        with open(os.path.join(DATA, "split_signers.json"), encoding="utf-8") as f:
            test_users = json.load(f)["test_users"]
        tr, va, te = split_by_users(rows, test_users, 0.15, 42)
    print(f"rows {len(rows)} | train {len(tr)} / val {len(va)} / test {len(te)}")
    out = os.path.join(MODELS, f"word_pose_body_{args.body_coef_word:.2f}_"
                                f"{os.path.basename(DATA)}.pt")
    model, device, best_epoch = train_one(args, tr, va, labels, out)
    if te:
        report(model, te, labels, device, args, "holdout body",
               per_class=not args.all_words)
    else:
        print("pretrain-all: test не используется; val top1 сохранён в checkpoint")


if __name__ == "__main__":
    main()
