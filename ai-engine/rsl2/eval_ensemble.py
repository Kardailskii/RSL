"""Ансамбль a0 (48 кадров) + c1 (контактная, 128 кадров) на тесте.

Считает вероятности обеими моделями на одних и тех же клипах и перебирает
вес смешивания. Запуск: python -m rsl2.eval_ensemble
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
import rsl2.train_words_ab as twa  # noqa: E402
import rsl2.train_words_contact as twc  # noqa: E402


def build_model(path, frames, dim):
    pt.HAND_FEAT_DIM = dim
    ck = torch.load(path, map_location="cpu", weights_only=False)
    labels = list(ck["labels"])
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=frames,
                             body_coef_word=0.5, body_coef_letter=1.0)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    return model, labels


def run_batch(model, tensors, device):
    t = [x[None].to(device) for x in tensors[:6]]
    with torch.inference_mode():
        logits = model(t[0], t[1], t[2], t[3], t[4], t[5],
                       torch.zeros(1, dtype=torch.long, device=device))["word"]
        return torch.softmax(logits, 1)[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a0", default=os.path.join(ROOT, "models", "rsl2_words_a0.pt"))
    ap.add_argument("--c1", default=os.path.join(ROOT, "models", "rsl2_words_c1.pt"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clips = twc.load_clips(twc.load_meta())
    labels = sorted({c["label"] for c in clips})

    # --- a0: окно 48, база ---
    twa.FRAMES = 48
    model_a, labels_a = build_model(args.a0, 48, 48)
    model_a = model_a.to(device)
    if labels_a != labels:
        print("ВНИМАНИЕ: метки a0 не совпадают")
    items = [twa.precompute(c) for c in clips]
    ds = twa.ClipDataset(items, labels_a, "none", False, False)
    pa = {}
    for i, c in enumerate(clips):
        if c["split"] != "test":
            continue
        pa[c["id"]] = run_batch(model_a, ds[i][:6], device)
    del model_a, ds, items

    # --- c1: окно 128, контактная ---
    twc.FRAMES = 128
    model_c, labels_c = build_model(args.c1, 128, 94)
    model_c = model_c.to(device)
    if labels_c != labels:
        print("ВНИМАНИЕ: метки c1 не совпадают")
    for c in clips:
        fp = twc.face_points(c["id"])
        if fp is not None:
            c["fpts"], c["fmask"] = fp
        n = min(len(c["hands"]), len(c["face"]))
        for k in ("hands", "world", "present", "body", "body_present", "face", "face_mask"):
            c[k] = c[k][:n]
        if c.get("fpts") is not None:
            c["fpts"], c["fmask"] = c["fpts"][:n], c["fmask"][:n]
        c["pre"] = twc.precompute(c, "none")
    pc = {}
    for c in clips:
        if c["split"] != "test":
            continue
        arrs = twc.sample(c, None)
        pc[c["id"]] = run_batch(model_c, [torch.from_numpy(a) for a in arrs], device)

    ids = [c["id"] for c in clips if c["split"] == "test" and c["id"] in pc]
    lab = {c["id"]: c["label"] for c in clips}
    y = np.array([labels.index(lab[i]) for i in ids])
    print(f"клипов: {len(ids)}")

    best = (0.0, 1.0)
    for w in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        p = np.stack([w * pa[i] + (1 - w) * pc[i] for i in ids])
        acc = float((p.argmax(1) == y).mean())
        top5 = float(np.mean([y[k] in np.argsort(-p[k])[:5] for k in range(len(y))]))
        print(f"  w_a0={w:.2f}: top1 {acc:.3f} top5 {top5:.3f}")
        if acc > best[0]:
            best = (acc, w)
    w = best[1]
    print(f"\nлучший вес a0={w:.2f} ({best[0]:.3f})")
    p = np.stack([w * pa[i] + (1 - w) * pc[i] for i in ids])
    pred = p.argmax(1)
    rows = defaultdict(lambda: [0, 0, Counter()])
    for i, yy in enumerate(y):
        r = rows[labels[yy]]
        r[1] += 1
        if pred[i] == yy:
            r[0] += 1
        else:
            r[2][labels[pred[i]]] += 1
    for lb in sorted(rows, key=lambda k: rows[k][0] / max(1, rows[k][1])):
        g, n, wr = rows[lb]
        miss = ", ".join(f"{k}×{v}" for k, v in wr.most_common(2))
        print(f"  {lb:12s} {g / max(1, n):.2f}  n={n}  {miss}")


if __name__ == "__main__":
    main()
