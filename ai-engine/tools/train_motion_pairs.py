"""Обучить маленькие motion-модели для пар «динамическая буква / двойник».

Пары: З/ты (слово), Ё/Е, Й/И, Щ/Ш (буквы).
Вход — 13 признаков траектории из rsl2.motion_type, модель — логистическая
регрессия. Результат: rsl2/motion_pairs.json (только числа, без sklearn).
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pose_tokens as pt  # noqa: E402
from rsl2 import motion_type  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, accuracy_score  # noqa: E402

PAIRS = [
    ("З", "ты", "word", "tail"),
    ("Ё", "Е", "letter", "both"),
    ("Й", "И", "letter", "both"),
    ("Щ", "Ш", "letter", "both"),
]


def clip_features(path, tail_only=False):
    z = np.load(path)
    hands = np.asarray(z["hands"], np.float32)
    mask = np.asarray(z["mask"] if "mask" in z.files else z["present"], np.float32)
    w = float(z["width"]) if "width" in z.files else 1080.0
    h = float(z["height"]) if "height" in z.files else 1920.0
    best = None
    for slot in range(2):
        hf = np.zeros((len(hands), 48), np.float32)
        hm = mask[:, slot].astype(np.float32)
        for i in range(len(hands)):
            if hm[i] > 0.5:
                hf[i] = pt.hand_features(hands[i, slot], int(w), int(h))
        vec = motion_type.features_from_hf(hf, hm, tail_only=tail_only)
        if vec is not None and (best is None or vec[4] > best[4]):
            best = vec
    return best


def bukva_rows(label, limit=0):
    meta = {}
    with open("data/bukva_dactyl/metadata.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["attachment_id"]] = r
    out = []
    for fn in sorted(os.listdir("data/bukva_dactyl")):
        if not fn.endswith(".npz"):
            continue
        row = meta.get(fn[:-4])
        if row is None or row["label"] != label:
            continue
        out.append((os.path.join("data/bukva_dactyl", fn), row["user_id"], label))
        if limit and len(out) >= limit:
            break
    return out


def slovo_rows(label):
    out = []
    for fn in sorted(os.listdir("data/slovo_words_v4")):
        if not fn.endswith(".npz"):
            continue
        p = os.path.join("data/slovo_words_v4", fn)
        z = np.load(p)
        if str(z["label"]) == label:
            out.append((p, str(z.get("user_id", "")), label))
    return out


def personal_rows(folder, label):
    out = []
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".npz"):
            continue
        p = os.path.join(folder, fn)
        z = np.load(p)
        if str(z["label"]) == label:
            out.append((p, str(z.get("user_id", "")), label))
    return out


def build(rows, feature_set="both"):
    X, users = [], []
    for p, user, _label in rows:
        vec = clip_features(p, tail_only=(feature_set == "tail"))
        if vec is None:
            continue
        X.append(vec)
        users.append(user)
    return np.asarray(X, np.float32), users


def fit_pair(pos_rows, neg_rows, name, feature_set="both", use_signers=True):
    Xp, up = build(pos_rows, feature_set)
    Xn, un = build(neg_rows, feature_set)
    X = np.vstack([Xp, Xn])
    y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    users = np.array(up + un)
    if len(Xp) < 4 or len(Xn) < 4:
        print(f"{name}: мало данных")
        return None
    # порог подбираем на signer-disjoint валидации, если исполнителей хватает
    thr = 0.5
    if use_signers and len(set(users)) >= 6:
        rng = np.random.default_rng(0)
        signers = sorted(set(users))
        rng.shuffle(signers)
        val = set(signers[:max(2, len(signers) // 4)])
        tr = np.array([u not in val for u in users])
        va = ~tr
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-6
        clf = LogisticRegression(max_iter=3000, class_weight="balanced")
        clf.fit((X[tr] - mu) / sd, y[tr])
        p = clf.predict_proba((X[va] - mu) / sd)[:, 1]
        best = (0.0, 0.5)
        for t in np.linspace(0.2, 0.8, 25):
            acc = accuracy_score(y[va], (p >= t).astype(int))
            if acc > best[0]:
                best = (acc, float(t))
        thr = best[1]
        auc = roc_auc_score(y[va], p) if len(set(y[va])) > 1 else float("nan")
        print(f"{name}: val signers {len(val)} auc {auc:.3f} acc {best[0]:.3f} thr {thr:.2f}")
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit((X - mu) / sd, y)
    return {
        "letter": name.split("/")[0],
        "other": name.split("/")[1],
        "kind": "word" if name.split("/")[1] == "ты" else "letter",
        "mean": mu.tolist(),
        "scale": sd.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": thr,
        "feature_set": feature_set,
        "n_pos": int(len(Xp)),
        "n_neg": int(len(Xn)),
    }


def eval_personal(model, pos_rows, neg_rows):
    mode = model.get("feature_set", "both")
    Xp, _ = build(pos_rows, mode)
    Xn, _ = build(neg_rows, mode)
    if not len(Xp) or not len(Xn):
        return
    pp = np.array([motion_type._prob(model, v) for v in Xp])
    pn = np.array([motion_type._prob(model, v) for v in Xn])
    y = np.r_[np.ones(len(pp)), np.zeros(len(pn))]
    p = np.r_[pp, pn]
    auc = roc_auc_score(y, p)
    t = float(model["threshold"])
    pred = (p >= t).astype(int)
    print(f"  личные: {model['letter']}/{model['other']} auc {auc:.3f} "
          f"acc {accuracy_score(y, pred):.3f} (порог {t:.2f}); "
          f"p_letter {np.round(np.sort(pp), 2)} p_other {np.round(np.sort(pn), 2)}")


def main():
    models = []
    for letter, other, kind, feature_set in PAIRS:
        print(f"== {letter}/{other} ({feature_set})")
        pos = bukva_rows(letter)
        neg = slovo_rows(other) if kind == "word" else bukva_rows(other)
        m = fit_pair(pos, neg, f"{letter}/{other}", feature_set=feature_set)
        if not m:
            continue
        eval_personal(m, personal_rows("data/custom/letters", letter),
                      personal_rows("data/custom/words", other) if kind == "word"
                      else personal_rows("data/custom/letters", other))
        models.append(m)
    out = os.path.join(ROOT, "rsl2", "motion_pairs.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"feature_names": list(motion_type.FEATURE_NAMES), "pairs": models},
                  f, ensure_ascii=False, indent=1)
    print("сохранено:", out, "пар:", len(models))


if __name__ == "__main__":
    main()
