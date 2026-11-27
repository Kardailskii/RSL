"""Сравнение агрегации окон букв: majority / avg / best.

Одна модель, одни окна — меняется только правило выбора ответа.
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import rsl2.train_letters as tl  # noqa: E402
from rsl2.letter_live import LetterLive  # noqa: E402

NULL = "нет буквы"


def aggregate(raw, mode):
    if not raw:
        return []
    if mode == "avg":
        acc = {}
        for v in raw:
            for lab, c in v:
                acc[lab] = acc.get(lab, 0.0) + c
        top = sorted(acc.items(), key=lambda x: -x[1])[:5]
        top = [(lab, c / len(raw)) for lab, c in top]
        return [] if top[0][0] == NULL else top
    if mode == "best":
        best = max(raw, key=lambda v: v[0][1])
        return [] if best[0][0] == NULL else best
    labels = [v[0][0] for v in raw]
    top_label, count = Counter(labels).most_common(1)[0]
    if count < 2:
        return []
    best = max((v for v in raw if v[0][0] == top_label), key=lambda v: v[0][1])
    return [] if best[0][0] == NULL else best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "rsl2_letters3.pt"))
    ap.add_argument("--clips", type=int, default=150)
    args = ap.parse_args()

    let = LetterLive(args.ckpt)
    meta = tl.load_meta()
    test = [(v, r) for v, r in meta.items() if r["train"] == "False"]
    step = max(1, len(test) // args.clips)
    test = test[::step][:args.clips]

    modes = ("majority", "avg", "best")
    stats = {m: {"emit": 0, "ok": 0, "err": Counter()} for m in modes}
    n = 0
    for vid, row in test:
        p = os.path.join(tl.DATA, vid + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        hands = np.asarray(z["hands"], np.float32)
        mask = np.asarray(z["mask"], np.float32)
        w, h = float(row["width"]), float(row["height"])
        seq = [let.features(hands[i, 0] if mask[i, 0] > 0.5 else None, w, h)
               for i in range(len(hands))]
        n += 1
        frames = let.frames
        if len(seq) <= frames:
            starts = [0]
        else:
            starts = np.linspace(0, len(seq) - frames, 3).round().astype(int)
        raw = [let.predict_raw(seq[s:s + frames]) for s in starts]
        raw = [v for v in raw if v]
        for m in modes:
            top = aggregate(raw, m)
            if top:
                stats[m]["emit"] += 1
                ok = top[0][0] == str(row["label"])
                stats[m]["ok"] += ok
                if not ok:
                    stats[m]["err"][f"{row['label']}->{top[0][0]}"] += 1
    print(f"клипов: {n}", flush=True)
    for m in modes:
        s = stats[m]
        prec = s["ok"] / max(1, s["emit"])
        print(f"{m:9s} emitted {s['emit']:3d}/{n}, correct {s['ok']:3d}, "
              f"precision {prec:.3f}, coverage {s['emit'] / max(1, n):.3f}", flush=True)
        if s["err"]:
            print("   ошибки:", dict(s["err"].most_common(6)), flush=True)


if __name__ == "__main__":
    main()
