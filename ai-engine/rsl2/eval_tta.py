"""TTA для live: несколько подокон, выровненных по концу клипа."""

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


def window(it, frac, frames):
    t = it["T"]
    span = max(4, int(round(t * frac)))
    start = t - span
    return np.linspace(start, t - 1, frames).round().astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "rsl2_words_a0.pt"))
    ap.add_argument("--fracs", default="1.0,0.9,0.8,0.7")
    args = ap.parse_args()

    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    labels = list(ck["labels"])
    cfg = ck.get("config", {})
    frames = int(cfg.get("frames", 48))
    z_mode = str(cfg.get("z", "none"))
    use_face = bool(cfg.get("face", False))
    pt.HAND_FEAT_DIM = 48 if z_mode == "none" else 69
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=frames, body_coef_word=0.5,
                             body_coef_letter=1.0, face_coef=1.0).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    items = load_items(frames)
    test = [it for it in items if it["split"] == "test"]
    fracs = [float(x) for x in args.fracs.split(",") if x.strip()]
    acc = {f: 0 for f in fracs}
    acc_all = 0
    n = 0
    with torch.inference_mode():
        for it in test:
            probs = []
            for f in fracs:
                idx = window(it, f, frames)
                hf = it["hf"][idx]
                if z_mode == "image":
                    hf = np.concatenate([hf, it["zi"][idx]], axis=-1)
                elif z_mode == "world":
                    hf = np.concatenate([hf, it["zw"][idx]], axis=-1)
                hm = it["hm"][idx]
                bf = it["bf"][idx]
                bm = it["bm"][idx]
                if use_face:
                    ff, fm = it["face"][idx], it["face_mask"][idx]
                else:
                    ff = np.zeros((frames, pt.FACE_FEAT_DIM), np.float32)
                    fm = np.zeros(frames, np.float32)
                ts = [torch.from_numpy(x[None]).to(device) for x in (hf, hm, bf, bm, ff, fm)]
                logits = model(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5],
                               torch.zeros(1, dtype=torch.long, device=device))["word"]
                p = torch.softmax(logits, 1)[0].cpu().numpy()
                probs.append(p)
                if labels[int(p.argmax())] == it["label"]:
                    acc[f] += 1
            avg = np.mean(probs, axis=0)
            if labels[int(avg.argmax())] == it["label"]:
                acc_all += 1
            n += 1
    for f in fracs:
        print(f"frac {f:.2f}: {acc[f]}/{n} = {acc[f] / max(1, n):.3f}")
    print(f"TTA avg: {acc_all}/{n} = {acc_all / max(1, n):.3f}")


if __name__ == "__main__":
    main()
