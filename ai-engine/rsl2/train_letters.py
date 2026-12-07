"""Буквы на v4-признаках: одна модель вместо ансамбля 11 сетей.

Данные: data/bukva_dactyl (npz: hands (T,2,21,3), mask (T,2)) + metadata.csv
(ширина/высота, train, user_id). Тело и лицо не используются — нули.

Запуск:
    python -m rsl2.train_letters --epochs 40 --steps 100 --frames 24
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402

DATA = os.path.join(ROOT, "data", "bukva_dactyl")
META = os.path.join(DATA, "metadata.csv")
OUT = os.path.join(ROOT, "models", "rsl2_letters.pt")
INIT = os.path.join(ROOT, "models", "rsl2_words_a44s.pt")


def load_meta():
    with open(META, encoding="utf-8") as f:
        return {r["attachment_id"]: r for r in csv.DictReader(f)}


def precompute(clip, z_mode="none"):
    t = len(clip["hands"])
    w, h = clip["w"], clip["h"]
    dim = 48 + (21 if z_mode == "image" else 0)
    hf = np.zeros((t, 2, dim), np.float32)
    hm = np.zeros((t, 2), np.float32)
    for i in range(t):
        for s in range(2):
            if clip["mask"][i, s] > 0.5:
                f = pt.hand_features(clip["hands"][i, s], w, h)
                if f[47] > 0.5:
                    f = f[:48]
                    if z_mode == "image":
                        k = clip["hands"][i, s]
                        palm = float(np.hypot(*(k[9, :2] - k[0, :2])))
                        if palm < 1e-3:
                            continue
                        f = np.concatenate([f, k[:, 2] / palm])
                    hf[i, s] = f
                    hm[i, s] = 1.0
    return {"hf": hf, "hm": hm, "T": t, "label": clip["label"], "split": clip["split"]}


def sample(item, frames, rng=None):
    t = item["T"]
    if rng is not None and t > 8:
        span = max(4, int(t * rng.uniform(0.85, 1.0)))
        start = int(rng.integers(0, t - span + 1))
        idx = np.linspace(start, start + span - 1, frames).round().astype(int)
    else:
        idx = np.linspace(0, t - 1, frames).round().astype(int)
    hf = item["hf"][idx]
    hm = item["hm"][idx]
    bf = np.zeros((frames, pt.BODY_FEAT_DIM), np.float32)
    bm = np.zeros(frames, np.float32)
    ff = np.zeros((frames, pt.FACE_FEAT_DIM), np.float32)
    fm = np.zeros(frames, np.float32)
    return hf, hm, bf, bm, ff, fm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--init", default=INIT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--extra-data", default="", help="npz с примерами «не буква»")
    ap.add_argument("--extra-label", default="нет буквы")
    ap.add_argument("--z", default="none", choices=("none", "image"))
    ap.add_argument("--merge-shch", action="store_true",
                    help="объединить Щ и Ш в один класс «Ш/Щ»")
    args = ap.parse_args()
    pt.HAND_FEAT_DIM = 48 + (21 if args.z == "image" else 0)

    meta = load_meta()
    clips = []
    for fn in sorted(os.listdir(DATA)):
        if not fn.endswith(".npz"):
            continue
        vid = fn[:-4]
        row = meta.get(vid)
        if row is None:
            continue
        z = np.load(os.path.join(DATA, fn))
        clips.append({
            "id": vid, "w": float(row["width"]), "h": float(row["height"]),
            "hands": np.asarray(z["hands"], np.float32),
            "mask": np.asarray(z["mask"], np.float32),
            "label": str(row["label"]),
            "split": "train" if row["train"] == "True" else "test",
        })
    labels = sorted({c["label"] for c in clips})
    if args.extra_data and os.path.isdir(args.extra_data):
        extra = 0
        for fn in sorted(os.listdir(args.extra_data)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(args.extra_data, fn))
            mask = z["mask"] if "mask" in z.files else z["present"]
            label = str(z["label"]) if "label" in z.files else args.extra_label
            clips.append({
                "id": fn[:-4], "w": float(z["width"]), "h": float(z["height"]),
                "hands": np.asarray(z["hands"], np.float32),
                "mask": np.asarray(mask, np.float32),
                "label": label, "split": "train",
            })
            extra += 1
        labels = sorted({c["label"] for c in clips})
        print(f"extra clips: {extra}", flush=True)
    if args.merge_shch:
        merged = 0
        for c in clips:
            if c["label"] in ("Ш", "Щ"):
                c["label"] = "Ш/Щ"
                merged += 1
        labels = sorted({c["label"] for c in clips})
        print(f"Щ/Ш объединены ({merged} клипов), классов {len(labels)}", flush=True)
    items = [precompute(c, args.z) for c in clips]
    train = [it for it in items if it["split"] == "train"]
    test = [it for it in items if it["split"] == "test"]
    print(f"клипов: {len(items)}, классов: {len(labels)}, train {len(train)} / test {len(test)}",
          flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedPoseModel(len(labels), len(labels), d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=args.frames, body_coef_word=0.5,
                             body_coef_letter=1.0).to(device)
    copied = 0
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        tgt = model.state_dict()
        src_labels = [str(x) for x in (ck.get("labels") or [])]
        label_index = {lab: i for i, lab in enumerate(labels)}
        for k, v in tgt.items():
            s = sd.get(k)
            if s is None:
                continue
            if k in ("letter_head.3.weight", "letter_head.3.bias") and s.shape == v.shape:
                tgt[k] = s
                copied += 1
                continue
            if k in ("letter_head.3.weight", "letter_head.3.bias") and src_labels \
                    and s.shape != v.shape and s.shape[1:] == v.shape[1:]:
                w = v.clone()
                n = 0
                for j, lab in enumerate(src_labels):
                    if lab in label_index:
                        w[label_index[lab]] = s[j]
                        n += 1
                if "Ш/Щ" in label_index:
                    pair = [j for j, lab in enumerate(src_labels) if lab in ("Ш", "Щ")]
                    if pair:
                        w[label_index["Ш/Щ"]] = torch.stack([s[j] for j in pair]).mean(0)
                        n += 1
                tgt[k] = w
                copied += 1
                print(f"letter_head: {n} классов по именам", flush=True)
                continue
            if k.startswith(("word_head", "letter_head", "word_adapter")):
                continue
            if k.endswith("hand_proj.weight") and s.shape[0] == v.shape[0] \
                    and s.shape[1] < v.shape[1]:
                w = v.clone()
                w[:, :s.shape[1]] = s
                tgt[k] = w
                copied += 1
                print(f"hand_proj: {s.shape[1]} -> {v.shape[1]}", flush=True)
                continue
            if s.shape == v.shape:
                tgt[k] = s
                copied += 1
            elif k.endswith("encoder.pos"):
                tgt[k] = torch.nn.functional.interpolate(
                    s.transpose(1, 2), size=v.shape[1], mode="linear",
                    align_corners=True).transpose(1, 2)
                copied += 1
        model.load_state_dict(tgt)
        print(f"init {os.path.basename(args.init)}: перенесено {copied}/{len(tgt)}", flush=True)

    n = len(train)
    order = np.arange(n)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = 0.0
    rng = np.random.default_rng()

    def to_tensors(chunk, train_mode):
        arrs = [sample(it, args.frames, rng if train_mode else None) for it in chunk]
        hf = torch.from_numpy(np.stack([a[0] for a in arrs])).to(device)
        hm = torch.from_numpy(np.stack([a[1] for a in arrs])).to(device)
        bf = torch.from_numpy(np.stack([a[2] for a in arrs])).to(device)
        bm = torch.from_numpy(np.asarray([a[3] for a in arrs], np.float32)).to(device)
        ff = torch.from_numpy(np.stack([a[4] for a in arrs])).to(device)
        fm = torch.from_numpy(np.asarray([a[5] for a in arrs], np.float32)).to(device)
        y = torch.tensor([labels.index(it["label"]) for it in chunk]).to(device)
        return hf, hm, bf, bm, ff, fm, y

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(order)
        total = 0.0
        done = 0
        for start in range(0, n, args.batch):
            if done >= args.steps:
                break
            chunk = [train[j] for j in order[start:start + args.batch]]
            hf, hm, bf, bm, ff, fm, y = to_tensors(chunk, True)
            task = torch.ones(len(chunk), dtype=torch.long, device=device)
            logits = model(hf, hm, bf, bm, ff, fm, task)["letter"]
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach())
            done += 1
        sched.step()

        model.eval()
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(test), 64):
                chunk = test[start:start + 64]
                hf, hm, bf, bm, ff, fm, y = to_tensors(chunk, False)
                task = torch.ones(len(chunk), dtype=torch.long, device=device)
                logits = model(hf, hm, bf, bm, ff, fm, task)["letter"]
                correct += int((logits.argmax(1) == y).sum())
        acc = correct / max(1, len(test))
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "labels": labels,
                        "config": {"frames": args.frames, "hand_dim": pt.HAND_FEAT_DIM,
                                   "z": args.z, "face": False, "kind": "letters"}}, args.out)
        if ep % 5 == 0 or ep == 1:
            print(f"ep {ep:02d} loss {total / max(1, done):.3f} test top1 {acc:.3f}", flush=True)
    print(f"ИТОГ {best:.3f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
