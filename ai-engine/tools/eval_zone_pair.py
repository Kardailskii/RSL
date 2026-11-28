"""Правило «у рта / на груди» поверх a44s для пары я / говорить."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsl2 import body_rel
from rsl2.word_live import WordLive

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "rsl2_words_a44s.pt")
META = os.path.join(ROOT, "data", "slovo_words_full", "metadata.csv")
NPZ = os.path.join(ROOT, "data", "slovo_words_v4")

PAIR = ("я", "говорить")


def clip_zone(z, w, h):
    t = len(z["hands"])
    zs = np.zeros((t, 2, body_rel.FEAT_PER_HAND), np.float32)
    for i in range(t):
        zs[i] = body_rel.zone_features(
            z["hands"][i], z["present"][i], z["body"][i], z["body_present"][i],
            float(w), float(h))
    return body_rel.aggregate(zs)


def main():
    rows = [r for r in csv.DictReader(open(META, encoding="utf-8"))
            if r["label"] in PAIR and r["split"] == "test"]
    rec = WordLive(model_path=MODEL, window=32, stride=2, conf_threshold=0.0)
    idx = {lab: i for i, lab in enumerate(rec.labels)}

    base_ok = rule_ok = 0
    for r in rows:
        z = np.load(os.path.join(NPZ, r["id"] + ".npz"))
        rec.reset()
        for i in range(len(z["hands"])):
            st = {"hands": z["hands"][i], "present": z["present"][i],
                  "world": z["world"][i], "body": z["body"][i],
                  "body_present": float(z["body_present"][i]),
                  "face": None, "face57": None, "face_mask": 0.0}
            rec.update_frame(st, float(r["width"]), float(r["height"]))
        p = rec.ema if rec.ema is not None else np.zeros(len(rec.labels), np.float32)
        true = r["label"]
        base = rec.labels[int(p.argmax())]
        base_ok += base == true

        agg = clip_zone(z, float(r["width"]), float(r["height"]))
        dy = max(float(agg[0, 1]), float(agg[1, 1]))
        tip = min(float(agg[0, 2]) if agg[0, 2] > 0 else 9.9,
                  float(agg[1, 2]) if agg[1, 2] > 0 else 9.9)
        pred = rec.labels[int(p.argmax())]
        if tip < 0.60:
            pred = "говорить"
        elif dy > 0.85 and p[idx["говорить"]] < 0.55:
            pred = "я"
        rule_ok += pred == true
    n = len(rows)
    print(f"клипов: {n} (я / говорить)")
    print(f"модель: {base_ok}/{n} = {base_ok / max(1, n):.3f}")
    print(f"модель + правило зон: {rule_ok}/{n} = {rule_ok / max(1, n):.3f}")


if __name__ == "__main__":
    main()
