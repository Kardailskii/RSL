# -*- coding: utf-8 -*-
"""Бинарный gate word-vs-letter на признаках unified encoder.

Нужен, чтобы дактиль не срабатывал как слово. Обучается на замороженном
encoder: pooled mean+max (d_model*2). В live применяется к тем же признакам.

Запуск:
    python tools/train_word_gate.py
    python tools/train_word_gate.py --refresh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_clip_dataset as pcd  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from train_unified import split_letters, split_words  # noqa: E402

MODEL = os.path.join(ROOT, "models", "unified_pose.pt")
FEATURES = os.path.join(ROOT, "cache", "word_gate_features.npz")
OUT = os.path.join(ROOT, "models", "word_gate.pt")


def extract(rows, model, device):
    ds = pcd.PoseClipDataset(rows, 96, False)
    feats = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(len(rows)):
            hf, hm, bf, bm, ff, fm, _, _ = ds.get(i)
            task = torch.zeros(1, dtype=torch.long, device=device)
            frame, frame_mask = model.encoder(
                torch.from_numpy(hf)[None].to(device),
                torch.from_numpy(hm)[None].to(device),
                torch.from_numpy(bf)[None].to(device),
                torch.from_numpy(bm)[None].to(device),
                torch.from_numpy(ff)[None].to(device),
                torch.from_numpy(fm)[None].to(device), task)
            feats.append(model._pool(frame, frame_mask)[0].cpu().numpy())
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(rows)} | {time.perf_counter() - t0:.0f}s")
    return np.stack(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(MODEL, map_location="cpu", weights_only=False)
    wl = list(ckpt["word_labels"])
    ll = list(ckpt["letter_labels"])
    model = UnifiedPoseModel(len(wl), len(ll), **ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    wr, _ = pcd.load_word_rows()
    lr, _ = pcd.load_letter_rows()
    test_users = json.load(open(os.path.join(
        pcd.WORD_DEFAULT, "split_signers.json"), encoding="utf-8"))["test_users"]
    wtr, wva, wte = split_words(wr, test_users, 0.15, 42)
    ltr, lva, lte = split_letters(lr, 0.1, 42)
    print(f"word {len(wtr)}/{len(wva)}/{len(wte)} | "
          f"letter {len(ltr)}/{len(lva)}/{len(lte)}")

    if os.path.exists(FEATURES) and not args.refresh:
        z = np.load(FEATURES)
        X = {k: z[k] for k in z.files}
        print("features cache:", FEATURES)
    else:
        print("word train..."); fwtr = extract(wtr, model, device)
        print("word val..."); fwva = extract(wva, model, device)
        print("word test..."); fwte = extract(wte, model, device)
        print("letter train..."); fltr = extract(ltr, model, device)
        print("letter val..."); flva = extract(lva, model, device)
        print("letter test..."); flte = extract(lte, model, device)
        X = {"xtr": np.concatenate([fwtr, fltr]),
             "xva": np.concatenate([fwva, flva]),
             "xte": np.concatenate([fwte, flte]),
             "ytr": np.r_[np.ones(len(fwtr)), np.zeros(len(fltr))],
             "yva": np.r_[np.ones(len(fwva)), np.zeros(len(flva))],
             "yte": np.r_[np.ones(len(fwte)), np.zeros(len(flte))]}
        os.makedirs(os.path.dirname(FEATURES), exist_ok=True)
        np.savez_compressed(FEATURES, **X)
        print("saved:", FEATURES)
    ytr = X["ytr"] if "ytr" in X else np.r_[np.ones(308), np.zeros(2049)]
    yva = X["yva"] if "yva" in X else np.r_[np.ones(48), np.zeros(227)]
    yte = X["yte"] if "yte" in X else np.r_[np.ones(124), np.zeros(429)]

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score, accuracy_score

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(X["xtr"], ytr)
    for name, x, y in (("val", X["xva"], yva), ("test", X["xte"], yte)):
        p = clf.predict_proba(x)[:, 1]
        print(name, "AUC", round(float(roc_auc_score(y, p)), 4),
              "acc@0.5", round(float(accuracy_score(y, p >= 0.5)), 4))
        for th in (0.3, 0.4, 0.5, 0.6, 0.7):
            pred = p >= th
            tpr = float((pred & (y == 1)).sum() / max((y == 1).sum(), 1))
            fpr = float((pred & (y == 0)).sum() / max((y == 0).sum(), 1))
            print(f"  th={th:.1f} word_keep {tpr:.3f} letter_false {fpr:.3f}")

    torch.save({"coef": torch.tensor(clf[-1].coef_[0], dtype=torch.float32),
                "bias": torch.tensor(float(clf[-1].intercept_[0]),
                                     dtype=torch.float32),
                "mean": torch.tensor(clf[0].mean_, dtype=torch.float32),
                "scale": torch.tensor(clf[0].scale_, dtype=torch.float32),
                "threshold": 0.5, "arch": "linear_word_gate"}, OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
