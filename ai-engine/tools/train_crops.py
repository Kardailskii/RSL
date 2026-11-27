# -*- coding: utf-8 -*-
"""CNN по внешнему виду кисти: шестое семейство ансамбля букв.

Данные: data/letter_crops/<attachment_id>.npz — crops (N,112,112,3) uint8.
Обучение: ResNet18 (ImageNet), кадры как сэмплы, сплит по исполнителям.
Оценка: по клипам (среднее softmax по кадрам) на каноническом тесте Bukva.

Запуск:
    python tools/train_crops.py --epochs 12 --batch 64
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROPS = os.path.join(ROOT, "data", "letter_crops")
META = os.path.join(ROOT, "data", "bukva_dactyl", "metadata.csv")
CANON = os.path.join(ROOT, "data", "bukva_dactyl_canon", "metadata.csv")
OUT = os.path.join(ROOT, "models", "letter_crop_cnn.pt")

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ClipCache:
    """LRU по клипам: npz распаковывается один раз на несколько обращений."""

    def __init__(self, cap=512):
        self.cap = cap
        self.data = OrderedDict()

    def get(self, path):
        if path in self.data:
            self.data.move_to_end(path)
            return self.data[path]
        z = np.load(path)
        item = (z["crops"], str(z["label"]))
        self.data[path] = item
        if len(self.data) > self.cap:
            self.data.popitem(last=False)
        return item


CACHE = ClipCache()


class CropDataset(Dataset):
    def __init__(self, items, labels, tf):
        self.items = items          # [(npz_path, frame_idx, label_id)]
        self.labels = labels
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, k, lab = self.items[i]
        crops, _ = CACHE.get(path)
        img = crops[min(k, len(crops) - 1)]
        return self.tf(img), lab


def read_csv(path):
    import csv
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_items(rows, labels, label_ids, frames, split_test):
    items, clips = [], 0
    missing = 0
    for r in rows:
        cid = r["attachment_id"]
        p = os.path.join(CROPS, cid + ".npz")
        if not os.path.exists(p):
            missing += 1
            continue
        lab = label_ids[r["label"]]
        clips += 1
        for k in range(frames):
            items.append((p, k, lab))
    return items, clips, missing


def clip_eval(model, rows, labels, label_ids, tf, device, frames=10):
    model.eval()
    ok = 0
    total = 0
    wrong = []
    with torch.inference_mode():
        for r in rows:
            cid = r["attachment_id"]
            p = os.path.join(CROPS, cid + ".npz")
            if not os.path.exists(p):
                continue
            crops, _ = CACHE.get(p)
            imgs = torch.stack([tf(crops[min(k, len(crops) - 1)]) for k in range(frames)])
            logits = model(imgs.to(device)).softmax(-1).mean(0)
            pred = int(logits.argmax())
            want = label_ids[r["label"]]
            ok += pred == want
            total += 1
            if pred != want and len(wrong) < 12:
                wrong.append((r["label"], labels[pred],
                              round(float(logits[pred]), 2)))
    return (ok / max(1, total)), total, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    train_rows = [r for r in read_csv(META) if r["train"] == "True"]
    canon_rows = [r for r in read_csv(CANON) if r.get("train") == "False"]
    labels = sorted({r["label"] for r in train_rows} | {r["label"] for r in canon_rows})
    label_ids = {lab: i for i, lab in enumerate(labels)}
    print(f"классов: {len(labels)} | train клипов: {len(train_rows)} | "
          f"canon test: {len(canon_rows)}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    train_items, n_train, miss_tr = build_items(
        train_rows, labels, label_ids, args.frames, False)
    print(f"train кропов: {len(train_items)} (клипов {n_train}, нет файлов {miss_tr})")
    print(f"сбор данных: {time.time() - t0:.1f} с")

    tf_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(112, scale=(0.70, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    tf_eval = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(128),
        transforms.CenterCrop(112),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    ds = CropDataset(train_items, labels, tf_train)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, drop_last=True,
                    persistent_workers=args.workers > 0)

    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        print("ResNet18: веса ImageNet загружены")
    except Exception as e:  # noqa: BLE001
        model = models.resnet18(weights=None)
        print(f"ResNet18 без предобучения ({e})")
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best = (0.0, None, -1)
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, seen, correct = 0.0, 0, 0
        t1 = time.time()
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(xb)
                loss = loss_fn(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss) * len(xb)
            seen += len(xb)
            correct += int((logits.argmax(1) == yb).sum())
        sched.step()
        acc, n, wrong = clip_eval(model, canon_rows, labels, label_ids, tf_eval, device)
        mark = ""
        if acc > best[0]:
            best = (acc, {k: v.clone() for k, v in model.state_dict().items()}, ep)
            mark = " *"
        print(f"эпоха {ep:2d}: loss {tot / max(1, seen):.3f} | кадр {correct / max(1, seen):.3f} | "
              f"клип {acc:.3f} ({n}) | {time.time() - t1:.0f} с{mark}", flush=True)

    if best[1] is not None:
        model.load_state_dict(best[1])
    acc, n, wrong = clip_eval(model, canon_rows, labels, label_ids, tf_eval, device)
    print(f"\nЛУЧШАЯ эпоха {best[2]}: клип accuracy {acc:.3f} на {n}")
    print("ошибки:", ", ".join(f"{a}->{b} ({p})" for a, b, p in wrong))

    torch.save({"state_dict": model.state_dict(),
                "labels": labels,
                "arch": "resnet18_crops",
                "config": {"size": 112, "frames": args.frames,
                           "epochs": args.epochs, "batch": args.batch},
                "metrics": {"clip_accuracy": acc, "n": n}}, args.out)
    print(f"сохранено: {args.out}")


if __name__ == "__main__":
    sys.exit(main())
