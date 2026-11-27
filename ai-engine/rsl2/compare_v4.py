"""Сравнение старых npz (slovo_words_full) и новых (slovo_words_v4)."""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(ROOT, "data", "slovo_words_full")
NEW = os.path.join(ROOT, "data", "slovo_words_v4")


def palm_len(k):
    return float(np.linalg.norm(k[9, :2] - k[0, :2]))


rows = []
with open(os.path.join(OLD, "metadata.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        p_old = os.path.join(ROOT, r["path"])
        p_new = os.path.join(NEW, r["id"] + ".npz")
        if not (os.path.exists(p_old) and os.path.exists(p_new)):
            continue
        o = np.load(p_old)
        n = np.load(p_new)
        rows.append((r["label"], r["split"], o, n, float(r["width"]), float(r["height"])))

print("клипов:", len(rows))
for name, split in (("train", "train"), ("test", "test")):
    sub = [x for x in rows if x[1] == split]
    if not sub:
        continue
    o_hand = np.mean([x[2]["mask"][:, 0].mean() for x in sub])
    o_hand1 = np.mean([x[2]["mask"][:, 1].mean() if x[2]["mask"].shape[1] > 1 else 0 for x in sub])
    n_hand = np.mean([x[3]["present"][:, 0].mean() for x in sub])
    n_hand1 = np.mean([x[3]["present"][:, 1].mean() for x in sub])
    o_face = np.mean([x[2]["face_mask"].mean() if "face_mask" in x[2] else 0 for x in sub])
    n_face = np.mean([x[3]["face_mask"].mean() for x in sub])
    n_body = np.mean([x[3]["body_present"].mean() for x in sub])
    o_body = np.mean([(x[2]["body_mask"].mean() if "body_mask" in x[2] else 0) for x in sub])
    t_old = np.mean([len(x[2]["hands"]) for x in sub])
    t_new = np.mean([len(x[3]["hands"]) for x in sub])
    palms = [palm_len(x[3]["hands"][i, 0]) for x in sub for i in range(min(5, len(x[3]["hands"])))
             if x[3]["present"][i, 0] > 0.5]
    print(f"{split}: n={len(sub)}")
    print(f"  T old/new: {t_old:.1f}/{t_new:.1f}")
    print(f"  hand0 old/new: {o_hand:.3f}/{n_hand:.3f}   hand1 old/new: {o_hand1:.3f}/{n_hand1:.3f}")
    print(f"  body old/new: {o_body:.3f}/{n_body:.3f}   face old/new: {o_face:.3f}/{n_face:.3f}")
    print(f"  palm new: median {np.median(palms):.1f} px, p10 {np.percentile(palms, 10):.1f}, p90 {np.percentile(palms, 90):.1f}")
