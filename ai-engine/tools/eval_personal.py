"""Оценка персональной модели на отложенных дублях.

Использование:
  python tools/eval_personal.py --ckpt models/rsl2_words_a44d.pt --data data/custom/words_va
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from rsl2 import train_words_ab as tw  # noqa: E402


def load_items(data_dir, labels):
    items = []
    for fn in sorted(os.listdir(data_dir)):
        if not fn.endswith(".npz"):
            continue
        z = np.load(os.path.join(data_dir, fn))
        label = str(z["label"])
        if label not in labels:
            print(f"[!] метка {label} отсутствует в чекпоинте, пропуск {fn}")
            continue
        clip = {
            "id": fn[:-4],
            "w": int(z["width"]) if "width" in z else 1280,
            "h": int(z["height"]) if "height" in z else 720,
            "hands": z["hands"], "world": z["world"], "present": z["present"],
            "body": z["body"], "body_present": z["body_present"],
            "face": z["face"], "face_mask": z["face_mask"],
            "label": label, "split": "test",
        }
        items.append(tw.precompute(clip))
    return items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/custom/words_va")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    ck = torch.load(os.path.join(ROOT, args.ckpt), map_location="cpu", weights_only=False)
    labels = list(ck["labels"])
    cfg = ck.get("config", {})
    frames = int(cfg.get("frames", 32))
    z_mode = cfg.get("z", "none")
    use_face = bool(cfg.get("face", False))

    tw.FRAMES = frames
    pt.HAND_FEAT_DIM = 48 if z_mode == "none" else 69

    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=frames, body_coef_word=0.5,
                             body_coef_letter=1.0, face_coef=1.0)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.to(args.device).eval()

    items = load_items(os.path.join(ROOT, args.data), labels)
    if not items:
        print("нет клипов для оценки")
        return 1
    ds = tw.ClipDataset(items, labels, z_mode, use_face, train=False)

    correct = 0
    per = {}
    top5 = 0
    with torch.inference_mode():
        for start in range(0, len(ds), args.batch):
            batch = [ds[i] for i in range(start, min(start + args.batch, len(ds)))]
            hf = torch.stack([b[0] for b in batch]).to(args.device)
            hm = torch.stack([b[1] for b in batch]).to(args.device)
            bf = torch.stack([b[2] for b in batch]).to(args.device)
            bm = torch.stack([b[3] for b in batch]).to(args.device)
            ff = torch.stack([b[4] for b in batch]).to(args.device)
            fm = torch.stack([b[5] for b in batch]).to(args.device)
            y = torch.stack([b[6] for b in batch]).to(args.device)
            out = model(hf, hm, bf, bm, ff, fm, torch.zeros(len(batch), dtype=torch.long,
                                                           device=args.device))
            probs = torch.softmax(out["word"], dim=1)
            k = min(5, probs.shape[1])
            top = probs.topk(k, dim=1).indices.cpu().numpy()
            pred = top[:, 0]
            for i, yi in enumerate(y.cpu().numpy()):
                lab = items[start + i]["label"]
                per.setdefault(lab, [0, 0])
                per[lab][1] += 1
                if pred[i] == yi:
                    correct += 1
                    per[lab][0] += 1
                if yi in top[i]:
                    top5 += 1

    n = len(ds)
    print(f"чекпоинт: {args.ckpt}")
    print(f"клипов: {n} | top-1: {correct / n:.3f} | top-5: {top5 / n:.3f}")
    print("по словам:")
    for lab in sorted(per):
        ok, tot = per[lab]
        mark = "" if ok == tot else "  <-- ошибка"
        print(f"  {lab:<12} {ok}/{tot}{mark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
