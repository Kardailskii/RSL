# -*- coding: utf-8 -*-
"""Первое unified-обучение: общий pose-encoder + word/letter heads.

Данные:
    words  — data/slovo_words_combo (hands + body/face)
    letters— data/slovo_dactyl + data/bukva_dactyl
Модель:
    UnifiedPoseModel, body_coef_word, body_coef_letter, face_coef.
Запуск:
    python train_unified.py --epochs 40 --body-coef-word 0.5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import pose_clip_dataset as pcd
from multi_task_model import UnifiedPoseModel

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")
DOCS = os.path.join(ROOT, "docs")


class TorchClipDataset(Dataset):
    def __init__(self, base):
        self.base = base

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


def split_words(rows, test_users, val_frac=0.15, seed=42):
    test_users = set(test_users)
    tr_pool = [r for r in rows if r["user_id"] not in test_users]
    te = [r for r in rows if r["user_id"] in test_users]
    by = {}
    for r in tr_pool:
        by.setdefault(r["label"], []).append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for items in by.values():
        rng.shuffle(items)
        n = max(1, round(len(items) * val_frac)) if len(items) > 1 else 0
        va += items[:n]
        tr += items[n:]
    return tr, va, te


def split_letters(rows, val_frac=0.1, seed=42):
    tr_pool = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    by = {}
    for r in tr_pool:
        by.setdefault(r["label"], []).append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for items in by.values():
        rng.shuffle(items)
        n = max(1, round(len(items) * val_frac)) if len(items) > 1 else 0
        va += items[:n]
        tr += items[n:]
    return tr, va, te


def topk(logits, y, k=5):
    k = min(k, logits.shape[1])
    top = logits.topk(k, dim=1).indices
    return (top[:, 0] == y).sum().item(), (top == y.unsqueeze(1)).any(1).sum().item()


def run_epoch(model, loader, device, opt, loss_fn, train=True, letter_weight=0.5):
    model.train(train)
    n_w = nw1 = nw5 = n_l = nl1 = nl5 = 0
    total = 0.0
    for batch in loader:
        hf, hm, bf, bm, ff, fm, y, task = (
            x.to(device, non_blocking=True) for x in batch)
        if train:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            out = model(hf, hm, bf, bm, ff, fm, task)
            wmask = task == 0
            lmask = task == 1
            loss = torch.zeros((), device=device)
            if wmask.any():
                loss = loss + loss_fn(out["word"][wmask], y[wmask])
                h1, h5 = topk(out["word"][wmask], y[wmask])
                nw1 += h1; nw5 += h5; n_w += int(wmask.sum())
            if lmask.any():
                ll = loss_fn(out["letter"][lmask], y[lmask])
                loss = loss + letter_weight * ll
                h1, h5 = topk(out["letter"][lmask], y[lmask])
                nl1 += h1; nl5 += h5; n_l += int(lmask.sum())
            if train:
                loss.backward()
                opt.step()
        total += float(loss.detach()) * y.numel()
    return {
        "loss": total / max(len(loader.dataset), 1),
        "word_top1": nw1 / max(n_w, 1), "word_top5": nw5 / max(n_w, 1),
        "letter_top1": nl1 / max(n_l, 1), "letter_top5": nl5 / max(n_l, 1),
        "n_word": n_w, "n_letter": n_l,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--body-coef-word", type=float, default=0.5)
    ap.add_argument("--body-coef-letter", type=float, default=1.0)
    ap.add_argument("--face-coef", type=float, default=1.0)
    ap.add_argument("--init-encoder", default="",
                    help="encoder из word-pretraining (.pt); головы не загружаются")
    ap.add_argument("--init-model", default="",
                    help="полный unified checkpoint (encoder + heads)")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="дообучать только головы/адаптеры")
    ap.add_argument("--letter-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    wr, wl = pcd.load_word_rows()
    lr, ll = pcd.load_letter_rows()
    test_users = json.load(open(os.path.join(
        pcd.WORD_DEFAULT, "split_signers.json"), encoding="utf-8"))["test_users"]
    wtr, wva, wte = split_words(wr, test_users, 0.15, 42)
    ltr, lva, lte = split_letters(lr, 0.1, 42)
    print(f"words: {len(wtr)}/{len(wva)}/{len(wte)} | "
          f"letters: {len(ltr)}/{len(lva)}/{len(lte)}")

    train_ds = TorchClipDataset(pcd.PoseClipDataset(
        wtr + ltr, args.frames, True, args.seed))
    va_ds = TorchClipDataset(pcd.PoseClipDataset(
        wva + lva, args.frames, False, args.seed))
    # 50/50 word/letter sampling
    nw, nl = len(wtr), len(ltr)
    weights = [1.0 / nw] * nw + [1.0 / nl] * nl
    sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch,
                                    replacement=True)
    dl_tr = DataLoader(train_ds, batch_size=args.batch, sampler=sampler,
                       num_workers=0, drop_last=True)
    dl_va = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    dl_wte = DataLoader(TorchClipDataset(pcd.PoseClipDataset(
        wte, args.frames, False)), batch_size=args.batch, shuffle=False)
    dl_lte = DataLoader(TorchClipDataset(pcd.PoseClipDataset(
        lte, args.frames, False)), batch_size=args.batch, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"d_model": args.d_model, "layers": args.layers, "heads": args.heads,
           "dropout": args.dropout, "max_frames": 128,
           "body_coef_word": args.body_coef_word,
           "body_coef_letter": args.body_coef_letter,
           "face_coef": args.face_coef}
    model = UnifiedPoseModel(len(wl), len(ll), **cfg).to(device)
    if args.init_encoder:
        ckpt = torch.load(args.init_encoder, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        enc = {k[len("encoder."):]: v for k, v in state.items()
               if k.startswith("encoder.")}
        if not enc:
            raise SystemExit(f"в {args.init_encoder} нет encoder.*")
        model.encoder.load_state_dict(enc, strict=True)
        print("encoder загружен:", args.init_encoder)
    if args.init_model:
        ckpt = torch.load(args.init_model, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print("unified model загружен:", args.init_model)
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        print("encoder заморожен")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state, bad = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_metrics = run_epoch(model, dl_tr, device, opt, loss_fn, True,
                               letter_weight=args.letter_weight)
        va_metrics = run_epoch(model, dl_va, device, opt, loss_fn, False,
                               letter_weight=args.letter_weight)
        sched.step()
        # основной критерий — буквы, word — контроль
        score = va_metrics["letter_top1"] + 0.5 * va_metrics["word_top1"]
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone()
                                       for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(f"epoch {epoch:3d} | loss {tr_metrics['loss']:.3f} | "
              f"val w {va_metrics['word_top1']:.3f} l {va_metrics['letter_top1']:.3f} "
              f"| {time.perf_counter()-t0:.1f}s")
        if bad >= args.patience:
            print("early stop")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(MODELS, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "word_labels": wl,
                "letter_labels": ll, "config": cfg, "arch": "unified"},
               os.path.join(MODELS, "unified_pose.pt"))
    print("сохранено models/unified_pose.pt")

    wm = run_epoch(model, dl_wte, device, opt, loss_fn, False,
                   letter_weight=args.letter_weight)
    lm = run_epoch(model, dl_lte, device, opt, loss_fn, False,
                   letter_weight=args.letter_weight)
    print(f"WORD test: top1 {wm['word_top1']:.3f} top5 {wm['word_top5']:.3f}")
    print(f"LETTER test: top1 {lm['letter_top1']:.3f} top5 {lm['letter_top5']:.3f}")


if __name__ == "__main__":
    main()
