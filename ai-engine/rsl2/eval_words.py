"""Точность по классам для контактной модели c1, с фокусом на проблемные слова.

Запуск:
    python -m rsl2.eval_words
    python -m rsl2.eval_words --words "Я,ТЫ,ВЫ,ЕДА,ХОТЕТЬ"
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
from rsl2.train_words_contact import (  # noqa: E402
    face_points, load_clips, load_meta, precompute, sample,
)

FOCUS = "Я,ТЫ,ВЫ,ЕДА,ХОТЕТЬ"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "rsl2_words_c1.pt"))
    ap.add_argument("--words", default=FOCUS)
    args = ap.parse_args()
    focus = {w.strip().lower() for w in args.words.split(",") if w.strip()}

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    labels = list(ck["labels"])
    cfg = ck.get("config", {})
    dim = int(cfg.get("hand_dim", 94))
    z_mode = cfg.get("z", "none")
    pt.HAND_FEAT_DIM = dim
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedPoseModel(len(labels), 33, d_model=192, layers=4, heads=4,
                             dropout=0.3, max_frames=cfg.get("frames", 96),
                             body_coef_word=0.5, body_coef_letter=1.0).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    clips = load_clips(load_meta())
    for c in clips:
        fp = face_points(c["id"])
        if fp is not None:
            c["fpts"], c["fmask"] = fp
        n = min(len(c["hands"]), len(c["face"]))
        for k in ("hands", "world", "present", "body", "body_present", "face", "face_mask"):
            c[k] = c[k][:n]
        if c.get("fpts") is not None:
            c["fpts"], c["fmask"] = c["fpts"][:n], c["fmask"][:n]
        c["pre"] = precompute(c, z_mode)

    test = [c for c in clips if c["split"] == "test"]
    total = defaultdict(int)
    good = defaultdict(int)
    wrong = defaultdict(Counter)
    with torch.inference_mode():
        for c in test:
            a = sample(c, None)
            t = [torch.from_numpy(x[None]).to(device) for x in a]
            logits = model(t[0], t[1], t[2], t[3], t[4], t[5],
                           torch.zeros(1, dtype=torch.long, device=device))["word"]
            pred = labels[int(logits.argmax(1))]
            total[c["label"]] += 1
            if pred == c["label"]:
                good[c["label"]] += 1
            else:
                wrong[c["label"]][pred] += 1

    print(f"чекпоинт: {os.path.basename(args.ckpt)}  тест: {len(test)}  классов: {len(total)}")
    print("\nВсе классы (худшие сверху):")
    rows = sorted(total, key=lambda k: good[k] / max(1, total[k]))
    for w in rows:
        acc = good[w] / max(1, total[w])
        mark = " <<<" if w.lower() in focus else ""
        miss = ", ".join(f"{p}×{n}" for p, n in wrong[w].most_common(3))
        print(f"  {w:12s} {acc:.2f}  n={total[w]:2d}  {('→ ' + miss) if miss else '':30s}{mark}")

    if focus:
        print("\nПроблемные слова:")
        for w in sorted(focus):
            if w.lower() not in total:
                print(f"  {w:12s} нет в тесте")
                continue
            acc = good[w] / max(1, total[w])
            miss = ", ".join(f"{p}×{n}" for p, n in wrong[w].most_common(5)) or "—"
            print(f"  {w:12s} {acc:.2f}  n={total[w]:2d}  путаницы: {miss}")


if __name__ == "__main__":
    main()
