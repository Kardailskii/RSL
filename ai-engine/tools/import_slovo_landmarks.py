# -*- coding: utf-8 -*-
"""Импорт Slovo Full Landmarks (HF) -> pose-датасет с hands/body/face.

Вход:
    data/raw/slovo_full_landmarks/data/{train,test}/*.parquet
    (скачивается tools/download_slovo_landmarks.py)

Выход:
    data/slovo_words_full/<video_id>.npz
      hands (T,2,21,3), mask (T,2),
      body (T,17,3), body_mask (T,),
      face (T,FACE_FEAT_DIM), face_mask (T,)
    metadata.csv, labels_core.json, labels_all.json, folds.json, split_signers.json

Режимы:
    python tools/import_slovo_landmarks.py --mode core
    python tools/import_slovo_landmarks.py --mode all

HF-датасет: karinversan/slovo-full-landmarks, лицензия CC BY-SA 4.0.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from slovo_words_to_dataset import parse_words_md  # noqa: E402

import pose_tokens as pt  # noqa: E402

DEFAULT_SRC = os.path.join(ROOT, "data", "raw", "slovo_full_landmarks")
DEFAULT_OUT = os.path.join(ROOT, "data", "slovo_words_full")
DEFAULT_WORDS = os.path.join(os.path.dirname(ROOT), "WORDS.md")
ANN = os.path.join(ROOT, "data", "annotations.csv")
LETTERS = set("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")


def label_sets(words_path):
    core = parse_words_md(words_path)
    all_words = set()
    with open(ANN, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            t = r["text"].strip()
            if t and t not in LETTERS and t != "no_event":
                all_words.add(t)
    all_words = sorted(all_words)
    labels_all = {i: w for i, w in enumerate(all_words)}
    return core, labels_all


def load_annotations():
    out = {}
    with open(ANN, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["attachment_id"]] = r
    return out


def _arr(x, shape_tail):
    try:
        a = np.asarray(x, np.float32)
    except Exception:  # noqa: BLE001
        return None
    if a.ndim != 1 + len(shape_tail) or tuple(a.shape[1:]) != tuple(shape_tail):
        return None
    return a


def _mask(x, t):
    try:
        m = np.asarray(x, np.float32).reshape(-1)
    except Exception:  # noqa: BLE001
        return np.zeros(t, np.float32)
    if m.shape[0] < t:
        m = np.pad(m, (0, t - m.shape[0]))
    return (m[:t] > 0.5).astype(np.float32)


def map_body(pose):
    """(T,33,3) MediaPipe -> (T,17,3) COCO; (T,17,3) оставляем."""
    if pose is None:
        return None
    if pose.shape[1] >= 33:
        return pose[:, pt.MP_POSE_TO_COCO, :]
    if pose.shape[1] >= 17:
        return pose[:, :17, :]
    return None


def make_folds(meta, n_splits=5):
    by_user = Counter(m["user_id"] for m in meta)
    users = sorted(by_user, key=lambda u: (-by_user[u], u))
    folds = [{"fold": i, "test_users": []} for i in range(n_splits)]
    load = [0] * n_splits
    for u in users:
        i = min(range(n_splits), key=lambda k: (load[k], k))
        folds[i]["test_users"].append(u)
        load[i] += by_user[u]
    for f in folds:
        f["test_users"].sort()
    return folds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--words-file", default=DEFAULT_WORDS)
    ap.add_argument("--mode", choices=("core", "all"), default="core")
    ap.add_argument("--split", choices=("train", "test", "all"), default="all")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args(argv)

    core, labels_all = label_sets(args.words_file)
    ann = load_annotations()
    core_lower = {w.casefold(): i for i, w in core.items()}
    all_lower = {w.casefold(): i for i, w in labels_all.items()}
    wanted = set(core_lower) if args.mode == "core" else set(all_lower)
    print(f"режим {args.mode}: слов {len(wanted)}")

    parquet_files = []
    splits = ("train", "test") if args.split == "all" else (args.split,)
    for split in splits:
        d = os.path.join(args.src, "data", split)
        if os.path.isdir(d):
            parquet_files += [os.path.join(d, f) for f in sorted(os.listdir(d))
                              if f.endswith(".parquet")]
    if not parquet_files:
        raise SystemExit(f"нет parquet в {args.src}; сначала download_slovo_landmarks.py")
    print("parquet-блоков:", len(parquet_files))
    os.makedirs(args.out, exist_ok=True)

    meta = []
    seen = 0
    skipped = Counter()
    cols = ["video_id", "gloss", "signer_id", "split", "width", "height",
            "hand_0", "hand_1", "pose", "face",
            "hand_0_mask", "hand_1_mask", "pose_mask", "face_mask"]

    for path in parquet_files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=16, columns=cols):
            for row in batch.to_pylist():
                seen += 1
                if seen % 2000 == 0:
                    print(f"  строк {seen}, сохранено {len(meta)}")
                vid = str(row["video_id"])
                ann_row = ann.get(vid)
                if ann_row is None:
                    skipped["not_in_annotations"] += 1
                    continue
                gloss = str(ann_row["text"]).strip()
                if gloss in LETTERS:
                    skipped["letter"] += 1
                    continue
                key = gloss.casefold()
                if key not in wanted:
                    continue
                canonical = (core[core_lower[key]] if args.mode == "core"
                             else labels_all[all_lower[key]])
                signer = str(ann_row.get("user_id") or row.get("signer_id") or "")
                h0 = _arr(row.get("hand_0"), (21, 3))
                h1 = _arr(row.get("hand_1"), (21, 3))
                pose = _arr(row.get("pose"), (33, 3))
                if pose is None:
                    pose = _arr(row.get("pose"), (17, 3))
                face_raw = _arr(row.get("face"), (468, 3))
                if face_raw is None:
                    face_raw = _arr(row.get("face"), (478, 3))
                lengths = [a.shape[0] for a in (h0, h1, pose, face_raw) if a is not None]
                if not lengths:
                    skipped["no_landmarks"] += 1
                    continue
                t = min(lengths)
                if t <= 0:
                    skipped["empty"] += 1
                    continue
                hands = np.zeros((t, 2, 21, 3), np.float32)
                hm = np.zeros((t, 2), np.float32)
                for slot, h in enumerate((h0, h1)):
                    m = _mask(row.get("hand_0_mask" if slot == 0 else "hand_1_mask"), t)
                    if h is not None:
                        hands[:t, slot] = h[:t]
                        hm[:, slot] = m
                body = map_body(pose[:t] if pose is not None else None)
                bm = _mask(row.get("pose_mask"), t)
                if body is None:
                    body = np.zeros((t, 17, 3), np.float32)
                    bm[:] = 0
                ff = np.zeros((t, pt.FACE_FEAT_DIM), np.float32)
                fm = _mask(row.get("face_mask"), t)
                if face_raw is not None:
                    for i in range(t):
                        if fm[i] > 0.5:
                            ff[i] = pt.face_features(face_raw[i])
                width = int(row.get("width") or 1)
                height = int(row.get("height") or 1)
                out = os.path.join(args.out, vid + ".npz")
                np.savez_compressed(out, hands=hands, mask=hm, body=body,
                                    body_mask=bm, face=ff, face_mask=fm)
                meta.append({
                    "id": vid,
                    "label": canonical,
                    "label_id_core": int(core_lower.get(key, -1)),
                    "label_id_all": int(all_lower.get(key, -1)),
                    "user_id": signer,
                    "split": str(row.get("split") or ""),
                    "T": t,
                    "width": width,
                    "height": height,
                    "hand_ratio": float(hm.max(axis=1).mean()),
                    "body_ratio": float(bm.mean()),
                    "face_ratio": float(fm.mean()),
                    "path": os.path.relpath(out, ROOT),
                })

    # core labels, all labels
    with open(os.path.join(args.out, "labels_core.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): w for i, w in core.items()}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "labels_all.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): w for i, w in labels_all.items()}, f, ensure_ascii=False, indent=1)

    # фиксированный holdout по signer-полю HF, плюс сбалансированные folds
    test_users = sorted({m["user_id"] for m in meta if m["split"].lower() == "test"})
    with open(os.path.join(args.out, "split_signers.json"), "w", encoding="utf-8") as f:
        json.dump({"test_users": test_users}, f, ensure_ascii=False, indent=1)
    folds = make_folds(meta, args.folds)
    with open(os.path.join(args.out, "folds.json"), "w", encoding="utf-8") as f:
        json.dump({"n_splits": args.folds, "folds": folds}, f,
                  ensure_ascii=False, indent=1)
    user_fold = {u: f["fold"] for f in folds for u in f["test_users"]}
    for m in meta:
        m["fold"] = user_fold.get(m["user_id"], -1)

    fields = ["id", "label", "label_id_core", "label_id_all", "user_id", "split",
              "fold", "T", "width", "height", "hand_ratio", "body_ratio",
              "face_ratio", "path"]
    with open(os.path.join(args.out, "metadata.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in sorted(meta, key=lambda x: (x["label"], x["id"])):
            w.writerow(m)

    print("\n=== ИТОГ ===")
    print("строк просмотрено:", seen)
    print("сохранено:", len(meta), "| пропущено:", dict(skipped))
    if meta:
        counts = Counter(m["label"] for m in meta)
        print("слов:", len(counts), "| мин/макс клипов:", min(counts.values()),
              "/", max(counts.values()))
        print("body_ratio:", round(np.mean([m["body_ratio"] for m in meta]), 3),
              "| face_ratio:", round(np.mean([m["face_ratio"] for m in meta]), 3))
        print("test signers:", len(test_users))


if __name__ == "__main__":
    main()
