"""Честный замер live-пути: WordLive по 120 тестовым npz capture2.

Считает: долю клипов, где модель хоть раз выдала правильное слово;
долю верных первых эмиссий; ложные эмиссии на клип.
"""

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rsl2.word_live import WordLive  # noqa: E402

META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
DATA = os.path.join(ROOT, "data", "slovo_words_v4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "rsl2_words_a0.pt"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--split", default="test")
    ap.add_argument("--stable", type=int, default=2)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--pad", default="end", choices=["end", "start"])
    ap.add_argument("--min-eval", type=int, default=16)
    args = ap.parse_args()

    with open(META, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == args.split
                and os.path.exists(os.path.join(DATA, r["id"] + ".npz"))]
    rec = WordLive(model_path=args.model, conf_threshold=args.conf, stable=args.stable,
                   stride=args.stride, pad=args.pad, min_eval=args.min_eval)
    per_class = {}
    hits = first_hits = 0
    emissions_total = false_total = 0
    for r in rows:
        z = np.load(os.path.join(DATA, r["id"] + ".npz"))
        rec.reset()
        got = None
        emitted = []
        for t in range(len(z["hands"])):
            st = {
                "hands": z["hands"][t], "present": z["present"][t],
                "world": z["world"][t],
                "body": z["body"][t], "body_present": z["body_present"][t],
                "face": None,
                "face57": z["face"][t] if "face" in z.files else None,
                "face_mask": float(z["face_mask"][t]) if "face_mask" in z.files else 0.0,
            }
            res = rec.update_frame(st, float(r["width"]), float(r["height"]))
            if res:
                emitted.append(res["word"])
                if got is None:
                    got = res["word"]
        label = r["label"]
        ok = label in emitted
        hits += int(ok)
        first_hits += int(got == label)
        emissions_total += len(emitted)
        false_total += sum(1 for e in emitted if e != label)
        c = per_class.setdefault(label, [0, 0, 0])
        c[0] += int(ok)
        c[1] += int(got == label)
        c[2] += 1
    n = len(rows)
    print(f"n {n} conf {args.conf} stable {args.stable} stride {args.stride} pad {args.pad}")
    print(f"any {hits}/{n} = {hits / max(1, n):.3f}")
    print(f"first {first_hits}/{n} = {first_hits / max(1, n):.3f}")
    print(f"emissions {emissions_total} false {false_total} per_clip {emissions_total / max(1, n):.2f}")
    bad = [(k, v) for k, v in sorted(per_class.items()) if v[0] < v[2]]
    if bad:
        print("слабые классы (any/first/all):")
        for k, v in bad:
            print(f"  {k}: {v[0]}/{v[1]}/{v[2]}")


if __name__ == "__main__":
    main()
