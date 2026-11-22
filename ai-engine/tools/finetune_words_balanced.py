# -*- coding: utf-8 -*-
"""Fine-tune только word-adapter/head: focal loss + веса слабых классов.

Encoder и letter-head заморожены, поэтому word-gate и буквы не меняются.
Результат: models/unified_pose_wordft.pt.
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
from train_unified import TorchClipDataset, split_words, topk  # noqa: E402

MODEL = os.path.join(ROOT, "models", "unified_pose.pt")
OUT = os.path.join(ROOT, "models", "unified_pose_wordft.pt")


def class_weights(model, rows, labels, device):
    ds = pcd.PoseClipDataset(rows, 96, False)
    correct = np.zeros(len(labels))
    total = np.zeros(len(labels))
    with torch.no_grad():
        for i, row in enumerate(rows):
            hf, hm, bf, bm, ff, fm, y, task = ds.get(i)
            out = model(torch.from_numpy(hf)[None].to(device),
                        torch.from_numpy(hm)[None].to(device),
                        torch.from_numpy(bf)[None].to(device),
                        torch.from_numpy(bm)[None].to(device),
                        torch.from_numpy(ff)[None].to(device),
                        torch.from_numpy(fm)[None].to(device),
                        torch.zeros(1, dtype=torch.long, device=device))["word"]
            correct[y] += int(out.argmax(1).item() == y)
            total[y] += 1
    acc = correct / np.maximum(total, 1)
    w = 1.0 + 1.0 * (1.0 - acc)
    print("val per-class acc:", {labels[i]: round(float(acc[i]), 2)
                                 for i in range(len(labels))})
    return torch.tensor(w, dtype=torch.float32, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    wl = list(ckpt["word_labels"])
    ll = list(ckpt["letter_labels"])
    model = UnifiedPoseModel(len(wl), len(ll), **ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    for p in model.word_adapter.parameters():
        p.requires_grad = True
    for p in model.word_head.parameters():
        p.requires_grad = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    rows, _ = pcd.load_word_rows()
    test_users = json.load(open(os.path.join(
        pcd.WORD_DEFAULT, "split_signers.json"), encoding="utf-8"))["test_users"]
    wtr, wva, wte = split_words(rows, test_users, 0.15, 42)
    print(f"words {len(wtr)}/{len(wva)}/{len(wte)}")
    weights = class_weights(model, wva, wl, device)

    dl_tr = DataLoader(TorchClipDataset(pcd.PoseClipDataset(
        wtr, 96, True, args.seed)), batch_size=args.batch, shuffle=True)
    dl_va = DataLoader(TorchClipDataset(pcd.PoseClipDataset(
        wva, 96, False)), batch_size=args.batch, shuffle=False)
    dl_te = DataLoader(TorchClipDataset(pcd.PoseClipDataset(
        wte, 96, False)), batch_size=args.batch, shuffle=False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, bad = -1.0, None, 0

    def loss_fn(logits, y):
        logp = F.log_softmax(logits, dim=1)
        pt = logp.gather(1, y[:, None]).squeeze(1).exp()
        focal = -((1.0 - pt) ** args.gamma) * logp.gather(
            1, y[:, None]).squeeze(1)
        return (focal * weights[y]).mean()

    def run(loader, train=False):
        model.train(train)
        n1 = n5 = n = 0
        total = 0.0
        for batch in loader:
            hf, hm, bf, bm, ff, fm, y, task = (
                x.to(device, non_blocking=True) for x in batch)
            if train:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                out = model(hf, hm, bf, bm, ff, fm, task)["word"]
                loss = loss_fn(out, y)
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
    print(f"WORD test: top1 {te1:.3f} top5 {te5:.3f} | loss {te_loss:.3f}")
    torch.save({"state_dict": model.state_dict(), "word_labels": wl,
                "letter_labels": ll, "config": ckpt["config"],
                "arch": "unified_wordft", "word_test_top1": te1,
                "word_test_top5": te5}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
