# -*- coding: utf-8 -*-
"""Distillation старого ансамбля букв в unified letter-head.

Encoder и word-head заморожены; обучаются только letter-adapter/head.
Teacher: cache/letter_teacher_probs.npz (11-сетевой ансамбль, test 0.867).
Результат: models/unified_pose_distill.pt (не перезаписывает основной checkpoint).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_clip_dataset as pcd  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from train_unified import (TorchClipDataset, split_letters, split_words,
                           topk)  # noqa: E402

MODEL = os.path.join(ROOT, "models", "unified_pose.pt")
TEACHER = os.path.join(ROOT, "cache", "letter_teacher_probs.npz")
OUT = os.path.join(ROOT, "models", "unified_pose_distill.pt")


class DistillClipDataset(TorchClipDataset):
    def __init__(self, base, teacher):
        super().__init__(base)
        self.teacher = teacher

    def __getitem__(self, i):
        return super().__getitem__(i) + (self.teacher[i],)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--unfreeze-last", action="store_true",
                    help="дообучить последний слой encoder + norm")
    ap.add_argument("--temporal", action="store_true",
                    help="добавить GRU/attention letter-pool")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    wl = list(ckpt["word_labels"])
    ll = list(ckpt["letter_labels"])
    cfg = dict(ckpt["config"])
    if args.temporal:
        cfg["letter_temporal"] = True
    model = UnifiedPoseModel(len(wl), len(ll), **cfg)
    model.load_state_dict(ckpt["state_dict"], strict=not args.temporal)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.letter_adapter.parameters():
        p.requires_grad = True
    for p in model.letter_head.parameters():
        p.requires_grad = True
    if args.temporal:
        for p in model.letter_gru.parameters():
            p.requires_grad = True
        for p in model.letter_att.parameters():
            p.requires_grad = True
    if args.unfreeze_last:
        for p in model.encoder.encoder.layers[-1].parameters():
            p.requires_grad = True
        for p in model.encoder.norm.parameters():
            p.requires_grad = True
    if args.temporal:
        out_path = OUT.replace(".pt", "_temporal.pt")
    elif args.unfreeze_last:
        out_path = OUT.replace(".pt", "_ft.pt")
    else:
        out_path = OUT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    rows, _ = pcd.load_letter_rows()
    ltr, lva, lte = split_letters(rows, 0.1, 42)
    z = np.load(TEACHER)
    assert list(z["id_tr"]) == [r["id"] for r in ltr]
    assert list(z["id_va"]) == [r["id"] for r in lva]
    assert list(z["id_te"]) == [r["id"] for r in lte]
    t_tr = torch.from_numpy(z["p_tr"]).float()
    t_va = torch.from_numpy(z["p_va"]).float()
    t_te = torch.from_numpy(z["p_te"]).float()
    print(f"letters {len(ltr)}/{len(lva)}/{len(lte)} | "
          f"teacher valid {int(z['v_tr'].sum())}/{int(z['v_va'].sum())}/"
          f"{int(z['v_te'].sum())}")

    dl_tr = DataLoader(DistillClipDataset(pcd.PoseClipDataset(
        ltr, 96, True, args.seed), t_tr), batch_size=args.batch,
        shuffle=True, num_workers=0)
    dl_va = DataLoader(DistillClipDataset(pcd.PoseClipDataset(
        lva, 96, False), t_va), batch_size=args.batch, shuffle=False)
    dl_te = DataLoader(DistillClipDataset(pcd.PoseClipDataset(
        lte, 96, False), t_te), batch_size=args.batch, shuffle=False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, bad = -1.0, None, 0

    def run(loader, train=False):
        model.train(train)
        n1 = n5 = n = 0
        total = 0.0
        for batch in loader:
            hf, hm, bf, bm, ff, fm, y, task, tb = (
                x.to(device, non_blocking=True) for x in batch)
            if train:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                out = model(hf, hm, bf, bm, ff, fm, task)["letter"]
                ce = F.cross_entropy(out, y, label_smoothing=0.05)
                kd = F.kl_div(F.log_softmax(out / args.temp, dim=1),
                              tb, reduction="batchmean") * args.temp ** 2
                loss = ce + args.alpha * kd
                if train:
                    loss.backward()
                    opt.step()
            h1, h5 = topk(out, y)
            n1 += h1; n5 += h5; n += y.numel()
            total += float(loss.detach()) * y.numel()
        return total / max(n, 1), n1 / max(n, 1), n5 / max(n, 1)

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr1, _ = run(dl_tr, True)
        va_loss, va1, va5 = run(dl_va, False)
        sched.step()
        score = va1 + 0.5 * va5
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"epoch {ep:3d} | tr {tr_loss:.3f} {tr1:.3f} | "
              f"val {va_loss:.3f} {va1:.3f}/{va5:.3f} | "
              f"{time.perf_counter() - t0:.1f}s")
        if bad >= args.patience:
            print("early stop")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    te_loss, te1, te5 = run(dl_te, False)
    print(f"LETTER test: top1 {te1:.3f} top5 {te5:.3f} | loss {te_loss:.3f}")

    wrows, _ = pcd.load_word_rows()
    tu = json.load(open(os.path.join(
        pcd.WORD_DEFAULT, "split_signers.json"), encoding="utf-8"))["test_users"]
    _, _, wte = split_words(wrows, tu, 0.15, 42)
    dl_w = DataLoader(TorchClipDataset(pcd.PoseClipDataset(
        wte, 96, False)), batch_size=args.batch, shuffle=False)
    wn = w1 = 0
    with torch.no_grad():
        for batch in dl_w:
            hf, hm, bf, bm, ff, fm, y, task = (
                x.to(device, non_blocking=True) for x in batch)
            out = model(hf, hm, bf, bm, ff, fm, task)["word"]
            w1 += int((out.argmax(1) == y).sum())
            wn += y.numel()
    wtop1 = w1 / max(wn, 1)
    print(f"WORD test after letter FT: top1 {wtop1:.3f}")

    torch.save({"state_dict": model.state_dict(), "word_labels": wl,
                "letter_labels": ll, "config": cfg,
                "arch": "unified_distill", "teacher": "old_ensemble_11",
                "test_top1": te1, "test_top5": te5,
                "word_test_top1": wtop1}, out_path)
    print("saved", out_path)


if __name__ == "__main__":
    main()
