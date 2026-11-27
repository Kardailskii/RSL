"""Пофайловая точность и путаницы для любого чекпоинта train_words_ab.

    python -m rsl2.eval_classes --ckpt models/rsl2_words_a0r.pt
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from multi_task_model import UnifiedPoseModel  # noqa: E402
from rsl2 import train_words_ab as twa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "rsl2_words_a0r.pt"))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    labels = list(ck["labels"])
    cfg = ck.get("config", {})
    frames = int(cfg.get("frames", 48))
    z_mode = cfg.get("z", "none")
    use_face = bool(cfg.get("face", False))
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
    items = [twa.precompute(c) for c in clips]
    pairs = [(c["id"], it) for c, it in zip(clips, items) if it["split"] == args.split]
    test = [it for _, it in pairs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=frames, body_coef_word=0.5,
                             body_coef_letter=1.0, face_coef=1.0).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()

    total = defaultdict(int)
    good = defaultdict(int)
    wrong = defaultdict(Counter)
    errors = []
    with torch.inference_mode():
        for vid, it in pairs:
            idx = np.linspace(0, it["T"] - 1, frames).round().astype(int)
            ts = [torch.from_numpy(np.asarray(it[k])[idx][None]).to(device)
                  for k in ("hf", "hm", "bf", "bm", "face", "face_mask")]
            logits = model(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5],
                           torch.zeros(1, dtype=torch.long, device=device))["word"]
            pred = labels[int(logits.argmax(1))]
            total[it["label"]] += 1
            if pred == it["label"]:
                good[it["label"]] += 1
            else:
                wrong[it["label"]][pred] += 1
                errors.append((vid, it["label"], pred, float(logits.softmax(1)[0].max())))

    print(f"{os.path.basename(args.ckpt)}  {args.split}: {len(test)} клипов")
    rows = sorted(total, key=lambda k: good[k] / max(1, total[k]))
    correct = sum(good.values())
    for w in rows:
        acc = good[w] / max(1, total[w])
        miss = ", ".join(f"{p}×{n}" for p, n in wrong[w].most_common(3))
        print(f"  {w:10s} {acc:.2f}  n={total[w]:2d}  {miss}")
    print(f"ИТОГО {correct}/{len(test)} = {correct / max(1, len(test)):.3f}")
    print(f"macro {np.mean([good[w] / max(1, total[w]) for w in total]):.3f}")
    print("ОШИБКИ (id, истина, предсказание, уверенность):")
    for e in errors:
        print(f"  {e[0]}  {e[1]} -> {e[2]}  {e[3]:.2f}")


if __name__ == "__main__":
    main()
