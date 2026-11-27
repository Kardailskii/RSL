"""Оценка класса «нет жеста»: ложные отказы на словах и срабатывания на негативах.

Запуск:
    python -m rsl2.eval_nogesture --ckpt models/rsl2_words_a45.pt
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
import rsl2.train_words_ab as twa  # noqa: E402

NEG = os.path.join(ROOT, "data", "slovo_words_v4_negtest")
NULL = "нет жеста"


def load_negatives():
    clips = []
    for fn in sorted(os.listdir(NEG)):
        if not fn.endswith(".npz"):
            continue
        z = np.load(os.path.join(NEG, fn))
        clips.append({
            "id": fn[:-4], "w": float(z["width"]), "h": float(z["height"]),
            "hands": np.asarray(z["hands"], np.float32),
            "world": np.asarray(z["world"], np.float32),
            "present": np.asarray(z["present"], np.float32),
            "body": np.asarray(z["body"], np.float32),
            "body_present": np.asarray(z["body_present"], np.float32),
            "face": np.asarray(z["face"], np.float32),
            "face_mask": np.asarray(z["face_mask"], np.float32),
            "label": NULL, "split": "test",
        })
    return clips


def load_positives():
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
    return clips


def predict(model, clips, labels, z_mode, use_face, device, batch=64):
    items = [twa.precompute(c) for c in clips]
    ds = twa.ClipDataset(items, labels, z_mode, use_face, False)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    out = []
    model.eval()
    with torch.inference_mode():
        for hf, hm, bf, bm, ff, fm, _y in dl:
            hf, hm, bf, bm = hf.to(device), hm.to(device), bf.to(device), bm.to(device)
            ff, fm = ff.to(device), fm.to(device)
            task = torch.zeros(hf.shape[0], dtype=torch.long, device=device)
            logits = model(hf, hm, bf, bm, ff, fm, task)["word"]
            out.extend(torch.softmax(logits, 1).cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "rsl2_words_a45.pt"))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    labels = list(ck["labels"])
    cfg = ck.get("config", {})
    pt.HAND_FEAT_DIM = int(cfg.get("hand_dim", 48))
    twa.FRAMES = int(cfg.get("frames", 32))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=twa.FRAMES,
                             body_coef_word=0.5, body_coef_letter=1.0).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    pos = [c for c in load_positives() if c["split"] == "test"]
    neg = load_negatives()
    z_mode = cfg.get("z", "none")
    use_face = bool(cfg.get("face", False))

    pp = predict(model, pos, labels, z_mode, use_face, device)
    correct = sum(labels[int(p.argmax())] == c["label"] for p, c in zip(pp, pos))
    rejected = sum(labels[int(p.argmax())] == NULL for p in pp)
    print(f"слова: {correct}/{len(pos)} = {correct / len(pos):.3f} top-1; "
          f"ложно отвергнуто «{NULL}»: {rejected}")

    conf = Counter()
    pp = predict(model, neg, labels, z_mode, use_face, device)
    hit = 0
    for p in pp:
        pred = labels[int(p.argmax())]
        if pred == NULL:
            hit += 1
        else:
            conf[pred] += 1
    print(f"негативы: «{NULL}» верно {hit}/{len(neg)} = {hit / max(1, len(neg)):.3f}")
    print("прочие предсказания на негативах:", dict(conf.most_common(8)))

    for tag, part in (("без рук", [c for c in neg if c["id"].endswith("_nohands")]),
                      ("статичные", [c for c in neg if not c["id"].endswith("_nohands")])):
        if not part:
            continue
        pq = predict(model, part, labels, z_mode, use_face, device)
        h = sum(labels[int(p.argmax())] == NULL for p in pq)
        print(f"  {tag}: {h}/{len(part)} = {h / len(part):.3f}")


if __name__ == "__main__":
    main()
