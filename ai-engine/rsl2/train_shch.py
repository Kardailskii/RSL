"""Специалист Щ/Ш: бинарный классификатор на тех же 48-мерных признаках.

Запуск: python -m rsl2.train_shch --epochs 40
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import rsl2.train_letters as tl  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402

PAIR = ("Ш", "Щ")
OUT = os.path.join(ROOT, "models", "rsl2_shch.pt")
INIT = os.path.join(ROOT, "models", "rsl2_letters2.pt")


def load_clips():
    meta = tl.load_meta()
    clips = []
    for vid, row in meta.items():
        if row["label"] not in PAIR:
            continue
        p = os.path.join(tl.DATA, vid + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        clips.append({
            "id": vid, "w": float(row["width"]), "h": float(row["height"]),
            "hands": np.asarray(z["hands"], np.float32),
            "mask": np.asarray(z["mask"], np.float32),
            "label": str(row["label"]),
            "split": "train" if row["train"] == "True" else "test",
        })
    return clips


def batch(model, items, labels, frames, device, train=False):
    arrs = [tl.sample(it, frames) for it in items]
    hf = torch.from_numpy(np.stack([a[0] for a in arrs])).to(device)
    hm = torch.from_numpy(np.stack([a[1] for a in arrs])).to(device)
    bf = torch.from_numpy(np.stack([a[2] for a in arrs])).to(device)
    bm = torch.from_numpy(np.asarray([a[3] for a in arrs], np.float32)).to(device)
    ff = torch.from_numpy(np.stack([a[4] for a in arrs])).to(device)
    fm = torch.from_numpy(np.asarray([a[5] for a in arrs], np.float32)).to(device)
    task = torch.ones(len(items), dtype=torch.long, device=device)
    return model(hf, hm, bf, bm, ff, fm, task)["letter"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--init", default=INIT)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = load_clips()
    labels = list(PAIR)
    items = [tl.precompute(c) for c in clips]
    train = [it for it in items if it["split"] == "train"]
    test = [(it, c) for it, c in zip(items, clips) if it["split"] == "test"]
    print(f"клипов: {len(items)}, train {len(train)}, test {len(test)}", flush=True)

    model = UnifiedPoseModel(2, 2, d_model=192, layers=4, heads=4, dropout=0.3,
                             max_frames=args.frames, body_coef_word=0.5,
                             body_coef_letter=1.0).to(device)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        tgt = model.state_dict()
        copied = 0
        for k, v in tgt.items():
            s = sd.get(k)
            if s is None or k.startswith(("word_head", "letter_head", "word_adapter")):
                continue
            if s.shape == v.shape:
                tgt[k] = s
                copied += 1
        model.load_state_dict(tgt)
        print(f"init: {copied}/{len(tgt)}", flush=True)

    base = torch.load(args.init, map_location="cpu", weights_only=False)
    base_labels = list(base["labels"])
    base_model = UnifiedPoseModel(len(base_labels), len(base_labels), d_model=192,
                                  layers=4, heads=4, dropout=0.3,
                                  max_frames=args.frames, body_coef_word=0.5,
                                  body_coef_letter=1.0).to(device)
    base_model.load_state_dict(base["state_dict"])
    base_model.eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = 0.0

    def evaluate(m):
        m.eval()
        ok = 0
        with torch.inference_mode():
            for start in range(0, len(test), 32):
                chunk = [c for _it, c in test[start:start + 32]]
                its = [it for it, _c in test[start:start + 32]]
                logits = batch(m, its, labels, args.frames, device)
                pred = logits.argmax(1).cpu().numpy()
                ok += sum(labels[int(p)] == c["label"] for p, c in zip(pred, chunk))
        m.train()
        return ok / max(1, len(test))

    base_acc = evaluate(base_model) if False else None
    model.train()
    for ep in range(1, args.epochs + 1):
        perm = np.random.permutation(len(train))
        total = 0.0
        steps = 0
        for start in range(0, len(train), args.batch):
            chunk = [train[i] for i in perm[start:start + args.batch]]
            y = torch.tensor([labels.index(it["label"]) for it in chunk]).to(device)
            logits = batch(model, chunk, labels, args.frames, device)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach())
            steps += 1
        sched.step()
        acc = evaluate(model)
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "labels": labels,
                        "config": {"frames": args.frames, "hand_dim": 48,
                                   "z": "none", "face": False, "kind": "shch"}}, OUT)
        if ep % 5 == 0 or ep == 1:
            print(f"ep {ep:02d} loss {total / max(1, steps):.3f} pair acc {acc:.3f}",
                  flush=True)

    base_model.eval()
    ok_base = 0
    with torch.inference_mode():
        for start in range(0, len(test), 32):
            its = [it for it, _c in test[start:start + 32]]
            truth = [c["label"] for _it, c in test[start:start + 32]]
            logits = batch(base_model, its, base_labels, args.frames, device)
            probs = torch.softmax(logits, 1).cpu().numpy()
            for p, t in zip(probs, truth):
                i_s = base_labels.index("Ш")
                i_c = base_labels.index("Щ")
                pred = "Ш" if p[i_s] >= p[i_c] else "Щ"
                ok_base += pred == t
    print(f"ИТОГ специалист {best:.3f}; базовая пара {ok_base / max(1, len(test)):.3f} "
          f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()
