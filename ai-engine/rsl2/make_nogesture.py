"""Негативные окна «нет жеста» из статических фрагментов клипов.

Берёт npz схемы v4, скользит окном FRAMES, отбирает окна, где запястья
почти не двигаются (разброс < --motion доли кадра), и сохраняет их как
отдельные клипы с меткой «нет жеста» для --extra-data.

Запуск:
    python -m rsl2.make_nogesture --split train --out data/slovo_words_v4_neg
    python -m rsl2.make_nogesture --split test --out data/slovo_words_v4_negtest
"""

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "slovo_words_v4")
META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
FRAMES = 32
LABEL = "нет жеста"

FIELDS = ("hands", "world", "present", "body", "body_present", "face", "face_mask")


def load_meta():
    with open(META, encoding="utf-8") as f:
        return {r["id"]: (float(r["width"]), float(r["height"])) for r in csv.DictReader(f)}


def motion_of(hands, present, w, h):
    best = 0.0
    for s in range(2):
        pts = [(float(k[s][0][0]) / w, float(k[s][0][1]) / h)
               for k, p in zip(hands, present) if p[s] > 0.5]
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        best = max(best, max(xs) - min(xs), max(ys) - min(ys))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=("train", "test"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "slovo_words_v4_neg"))
    ap.add_argument("--per-clip", type=int, default=2)
    ap.add_argument("--motion", type=float, default=0.04)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--mode", default="both", choices=("static", "nohands", "both"))
    ap.add_argument("--nohands-stride", type=int, default=3)
    args = ap.parse_args()

    meta = load_meta()
    os.makedirs(args.out, exist_ok=True)
    total = empty = static = nohands = 0
    clip_i = -1
    for fn in sorted(os.listdir(DATA)):
        if not fn.endswith(".npz"):
            continue
        vid = fn[:-4]
        if vid not in meta:
            continue
        z = np.load(os.path.join(DATA, fn))
        if str(z["split"]) != args.split:
            continue
        clip_i += 1
        w, h = meta[vid]
        hands = np.asarray(z["hands"], np.float32)
        present = np.asarray(z["present"], np.float32)
        t = len(hands)
        if t < FRAMES:
            continue
        picks = {"empty": [], "static": []}
        for i in range(0, t - FRAMES + 1, args.stride):
            win_h = hands[i:i + FRAMES]
            win_p = present[i:i + FRAMES]
            ratio = float(np.mean([1.0 if p.sum() > 0 else 0.0 for p in win_p]))
            if ratio == 0.0:
                picks["empty"].append(i)
            elif motion_of(win_h, win_p, w, h) < args.motion:
                picks["static"].append(i)

        chosen = []
        if args.mode in ("static", "both") and picks["empty"]:
            chosen.append(picks["empty"][len(picks["empty"]) // 2])
            empty += 1
        if args.mode in ("static", "both") and picks["static"]:
            k = min(args.per_clip, len(picks["static"]))
            idx = np.linspace(0, len(picks["static"]) - 1, k).round().astype(int)
            chosen.extend(picks["static"][j] for j in idx)
            static += k
        for i in chosen:
            out = {k: np.array(z[k][i:i + FRAMES]) for k in FIELDS}
            out["label"] = LABEL
            out["width"] = w
            out["height"] = h
            np.savez_compressed(os.path.join(args.out, f"neg_{vid}_{i:03d}.npz"), **out)
            total += 1

        if args.mode in ("nohands", "both") and clip_i % args.nohands_stride == 0:
            i = max(0, (t - FRAMES) // 2)
            out = {k: np.array(z[k][i:i + FRAMES]) for k in FIELDS}
            out["hands"][:] = 0.0
            out["world"][:] = 0.0
            out["present"][:] = 0.0
            out["label"] = LABEL
            out["width"] = w
            out["height"] = h
            np.savez_compressed(os.path.join(args.out, f"neg_{vid}_nohands.npz"), **out)
            total += 1
            nohands += 1

    print(f"окон: {total} (пустых {empty}, статичных {static}, без рук {nohands}) "
          f"-> {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
