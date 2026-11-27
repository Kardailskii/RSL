"""Парный ансамбль двух чекпоинтов с одинаковыми признаками (a0 + a0a)."""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from rsl2 import train_words_ab as twa  # noqa: E402


def load_model(path, labels, frames):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                         dropout=0.3, max_frames=frames, body_coef_word=0.5,
                         body_coef_letter=1.0, face_coef=1.0)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def load_items(frames):
    twa.FRAMES = frames
    meta = twa.load_meta()
    clips = []
    for fn in sorted(os.listdir(twa.DATA)):
        if not fn.endswith(".npz"):
            continue
        vid = fn[:-4]
        if vid not in meta:
            continue
        z = np.load(os.path.join(twa.DATA, fn))
        clips.append({
            "id": vid, "w": meta[vid][0], "h": meta[vid][1],
            "hands": np.asarray(z["hands"], np.float32),
            "world": np.asarray(z["world"], np.float32),
            "present": np.asarray(z["present"], np.float32),
            "body": np.asarray(z["body"], np.float32),
            "body_present": np.asarray(z["body_present"], np.float32),
            "face": np.asarray(z["face"], np.float32),
            "face_mask": np.asarray(z["face_mask"], np.float32),
            "label": str(z["label"]), "split": str(z["split"]),
        })
    return [twa.precompute(c) for c in clips]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=os.path.join(ROOT, "models", "rsl2_words_a0.pt"))
    ap.add_argument("--b", default=os.path.join(ROOT, "models", "rsl2_words_a0a.pt"))
    args = ap.parse_args()

    cka = torch.load(args.a, map_location="cpu", weights_only=False)
    labels = list(cka["labels"])
    frames = int(cka["config"].get("frames", 48))
    pt.HAND_FEAT_DIM = 48
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ma = load_model(args.a, labels, frames).to(device)
    mb = load_model(args.b, labels, frames).to(device)

    items = [it for it in load_items(frames) if it["split"] == "test"]
    pa, pb, y = [], [], []
    with torch.inference_mode():
        for it in items:
            idx = np.linspace(0, it["T"] - 1, frames).round().astype(int)
            ff = np.zeros((frames, pt.FACE_FEAT_DIM), np.float32)
            fm = np.zeros(frames, np.float32)
            ts = [torch.from_numpy(np.asarray(it[k])[idx][None]).to(device)
                  for k in ("hf", "hm", "bf", "bm")]
            ts += [torch.from_numpy(ff[None]).to(device),
                   torch.from_numpy(fm[None]).to(device)]
            task = torch.zeros(1, dtype=torch.long, device=device)
            pa.append(torch.softmax(ma(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], task)["word"], 1)[0].cpu().numpy())
            pb.append(torch.softmax(mb(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], task)["word"], 1)[0].cpu().numpy())
            y.append(labels.index(it["label"]))
    pa, pb, y = np.stack(pa), np.stack(pb), np.asarray(y)
    n = len(y)
    for w in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0):
        pred = (w * pa + (1 - w) * pb).argmax(1)
        acc = float((pred == y).mean())
        print(f"w_a0 {w:.1f}: {acc:.3f}")


if __name__ == "__main__":
    main()
