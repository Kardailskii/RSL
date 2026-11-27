"""Проверка класса «нет буквы»: буквы (не просели?) и чужие клипы (ловятся?)."""

import argparse
import os
import sys
from collections import Counter

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import rsl2.train_letters as tl  # noqa: E402
import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402

NULL = "нет буквы"


def load_negatives(path):
    clips = []
    for fn in sorted(os.listdir(path)):
        if not fn.endswith(".npz"):
            continue
        z = np.load(os.path.join(path, fn))
        clips.append({
            "id": fn[:-4], "w": float(z["width"]), "h": float(z["height"]),
            "hands": np.asarray(z["hands"], np.float32),
            "mask": np.asarray(z["mask"], np.float32),
            "label": NULL, "split": "test",
        })
    return clips


def predict(model, clips, labels, frames, device, z_mode="none", batch=64):
    out = []
    with torch.inference_mode():
        for i in range(0, len(clips), batch):
            chunk = clips[i:i + batch]
            arrs = [tl.sample(tl.precompute(c, z_mode), frames) for c in chunk]
            hf = torch.from_numpy(np.stack([a[0] for a in arrs])).to(device)
            hm = torch.from_numpy(np.stack([a[1] for a in arrs])).to(device)
            bf = torch.from_numpy(np.stack([a[2] for a in arrs])).to(device)
            bm = torch.from_numpy(np.asarray([a[3] for a in arrs], np.float32)).to(device)
            ff = torch.from_numpy(np.stack([a[4] for a in arrs])).to(device)
            fm = torch.from_numpy(np.asarray([a[5] for a in arrs], np.float32)).to(device)
            task = torch.ones(len(chunk), dtype=torch.long, device=device)
            logits = model(hf, hm, bf, bm, ff, fm, task)["letter"]
            out.extend(torch.softmax(logits, 1).cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "rsl2_letters2.pt"))
    ap.add_argument("--neg", default=os.path.join(ROOT, "data", "letters_neg_test"))
    ap.add_argument("--letters", type=int, default=200)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    labels = list(ck["labels"])
    merged = "Ш/Щ" in labels

    def norm(lab):
        return "Ш/Щ" if merged and lab in ("Ш", "Щ") else lab
    cfg = ck["config"]
    frames = int(cfg["frames"])
    z_mode = str(cfg.get("z", "none"))
    pt.HAND_FEAT_DIM = 48 + (21 if z_mode == "image" else 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedPoseModel(len(labels), len(labels), d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=frames,
                             body_coef_word=0.5, body_coef_letter=1.0).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    meta = tl.load_meta()
    test = [(vid, row) for vid, row in meta.items() if row["train"] == "False"]
    step = max(1, len(test) // args.letters)
    test = test[::step][:args.letters]
    clips = []
    for vid, row in test:
        p = os.path.join(tl.DATA, vid + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        clips.append({
            "id": vid, "w": float(row["width"]), "h": float(row["height"]),
            "hands": np.asarray(z["hands"], np.float32),
            "mask": np.asarray(z["mask"], np.float32),
            "label": str(row["label"]), "split": "test",
        })
    probs = predict(model, clips, labels, frames, device, z_mode)
    correct = sum(labels[int(p.argmax())] == norm(c["label"]) for p, c in zip(probs, clips))
    false_null = sum(labels[int(p.argmax())] == NULL for p in probs)
    print(f"буквы: {correct}/{len(clips)} = {correct / max(1, len(clips)):.3f}; "
          f"ложно «{NULL}»: {false_null}", flush=True)

    neg = load_negatives(args.neg)
    if neg:
        probs = predict(model, neg, labels, frames, device, z_mode)
        hit = sum(labels[int(p.argmax())] == NULL for p in probs)
        other = Counter(labels[int(p.argmax())] for p in probs
                        if labels[int(p.argmax())] != NULL)
        print(f"чужие клипы: «{NULL}» {hit}/{len(neg)} = {hit / len(neg):.3f}",
              flush=True)
        print("остальное:", dict(other.most_common(8)), flush=True)


if __name__ == "__main__":
    main()
