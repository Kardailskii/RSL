# -*- coding: utf-8 -*-
"""Slovo: слова-жесты из MediaPipe-лэндмарков.

Вход:
    data/annotations.csv          — attachment_id, text, user_id, train, width, height
    data/slovo_mediapipe.json     — {"<attachment_id>": [кадр, ...]}, кадр = {"hand 1": ...}
    WORDS.md                      — 24 слова (20 core + 4 приветствия), источник истины

Выход:
    data/slovo_words/<attachment_id>.npz   — hands (T,2,21,3), mask (T,2), body_present=0
    data/slovo_words/metadata.csv          — id, label, label_id_core/all, user_id,
                                              split, fold, T, width, height, hand_ratio, path
    data/slovo_words/labels_core.json      — 24 слова из WORDS.md
    data/slovo_words/labels_all.json       — все 967 слов (без no_event)
    data/slovo_words/folds.json            — 5-fold GroupKFold по исполнителям
    data/slovo_words/split_signers.json    — 20% исполнителей в test (быстрый holdout)

Dry-run только на 24 слова:
    python tools/slovo_words_to_dataset.py --mode core

Все 967 слов (долгая операция — сначала согласовать):
    python tools/slovo_words_to_dataset.py --mode all
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter

import ijson
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
DATA = os.path.join(ROOT, "data")
DEFAULT_ANN = os.path.join(DATA, "annotations.csv")
DEFAULT_JSON = os.path.join(DATA, "slovo_mediapipe.json")
DEFAULT_WORDS = os.path.join(REPO, "WORDS.md")
DEFAULT_OUT = os.path.join(DATA, "slovo_words")

HAND_KEYS = ("hand 1", "hand 2")
LETTERS = set("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")


def parse_words_md(path):
    """Вернуть {id: word} для ready-слов из таблиц WORDS.md."""
    labels = {}
    in_words = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("## 1. Основные 20 слов"):
                in_words = True
                continue
            if line.startswith("## 2. Приветствия из Slovo"):
                in_words = True
                continue
            if line.startswith("## 3."):
                in_words = False
                continue
            if not in_words or not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 7 or not cells[0].isdigit():
                continue
            idx, word, status = int(cells[0]), cells[1], cells[6]
            if status == "ready":
                labels[idx] = word
    if not labels:
        raise SystemExit(f"не удалось прочитать слова из {path}")
    return dict(sorted(labels.items()))


def load_annotations(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["attachment_id"]] = r
    return rows


def frame_to_arrays(frame):
    """Один кадр -> (2,21,3) и (2,)."""
    hands = np.zeros((2, 21, 3), np.float32)
    mask = np.zeros(2, np.float32)
    for slot, key in enumerate(HAND_KEYS):
        pts = frame.get(key)
        if not pts or len(pts) != 21:
            continue
        hands[slot] = [[p["x"], p["y"], p.get("z", 0.0)] for p in pts]
        mask[slot] = 1.0
    return hands, mask


def assign_folds(meta, n_splits=5, seed=42):
    """5-фолдовый GroupKFold по user_id + фиксированный 20% test."""
    users = sorted({m["user_id"] for m in meta})
    if not users:
        return [], set()
    rng = random.Random(seed)
    rng.shuffle(users)
    n_test = max(1, round(len(users) * 0.2))
    test_users = set(users[:n_test])
    folds = [{"fold": i, "test_users": []} for i in range(n_splits)]
    for i, user in enumerate(users):
        fold = i % n_splits
        folds[fold]["test_users"].append(user)
    for m in meta:
        m["fold"] = users.index(m["user_id"]) % n_splits
        m["split"] = "test" if m["user_id"] in test_users else "train"
    for f in folds:
        f["test_users"].sort()
    return folds, test_users


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slovo words -> dataset")
    ap.add_argument("--mode", choices=("core", "all"), default="core",
                    help="core = 24 слова из WORDS.md (dry-run), all = все 967 слов")
    ap.add_argument("--annotations", default=DEFAULT_ANN)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--words-file", default=DEFAULT_WORDS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--reuse-existing", action=argparse.BooleanOptionalAction,
                    default=True, help="не перезаписывать уже готовые npz")
    args = ap.parse_args(argv)

    core = parse_words_md(args.words_file)
    core_word_to_id = {w: i for i, w in core.items()}
    ann = load_annotations(args.annotations)
    all_words = sorted({r["text"].strip() for r in ann.values()
                        if r["text"].strip() not in LETTERS
                        and r["text"].strip() != "no_event"})
    labels_all = {i: w for i, w in enumerate(all_words)}
    word_to_all = {w: i for i, w in labels_all.items()}

    if args.mode == "core":
        wanted = set(core.values())
        labels = core
    else:
        wanted = set(all_words)
        labels = {i: w for i, w in enumerate(all_words)}
    word_to_id = {w: i for i, w in labels.items()}

    target_ids = {vid for vid, row in ann.items()
                  if row["text"].strip() in wanted}
    if not target_ids:
        raise SystemExit("не найдено ни одного клипа для выбранных слов")

    print(f"режим: {args.mode} | слов: {len(wanted)} | клипов-целей: {len(target_ids)}")
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.out, "labels_core.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): w for i, w in core.items()}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "labels_all.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): w for i, w in labels_all.items()}, f,
                  ensure_ascii=False, indent=1)

    meta = []
    found = set()
    skipped = Counter()
    seen = 0
    with open(args.json, "rb") as fjson:
        for vid, frames in ijson.kvitems(fjson, ""):
            seen += 1
            if seen % 2000 == 0:
                print(f"  просмотрено {seen}, сохранено {len(found)}")
            if vid not in target_ids:
                continue
            row = ann.get(vid)
            if row is None:
                skipped["not_in_ann"] += 1
                continue
            label = row["text"].strip()
            if label not in word_to_id:
                skipped["not_word"] += 1
                continue
            out = os.path.join(args.out, vid + ".npz")
            hands = mask = None
            if args.reuse_existing and os.path.exists(out):
                try:
                    z = np.load(out)
                    hands = np.asarray(z["hands"], np.float32)
                    mask = np.asarray(z["mask"], np.float32)
                except Exception:  # noqa: BLE001
                    hands = mask = None
            if hands is None:
                try:
                    arr = [frame_to_arrays(fr) for fr in frames]
                except Exception:  # noqa: BLE001
                    skipped["bad_frames"] += 1
                    continue
                if not arr:
                    skipped["empty"] += 1
                    continue
                hands = np.stack([a[0] for a in arr])
                mask = np.stack([a[1] for a in arr])
                if not np.isfinite(hands).all():
                    skipped["nan"] += 1
                    continue
                np.savez_compressed(out, hands=hands, mask=mask,
                                    body_present=np.array(0, np.int8))
            t = hands.shape[0]
            hand_ratio = float(mask.max(axis=1).mean())
            meta.append({
                "id": vid,
                "label": label,
                "label_id_core": int(core_word_to_id.get(label, -1)),
                "label_id_all": int(word_to_all[label]),
                "user_id": row["user_id"],
                "train_flag": row["train"],
                "T": t,
                "width": int(float(row["width"])),
                "height": int(float(row["height"])),
                "hand_ratio": hand_ratio,
                "path": os.path.relpath(out, ROOT),
            })
            found.add(vid)
            if len(found) % 100 == 0:
                print(f"  сохранено {len(found)}/{len(target_ids)}")

    folds, test_users = assign_folds(meta, n_splits=args.folds)
    with open(os.path.join(args.out, "folds.json"), "w", encoding="utf-8") as f:
        json.dump({"n_splits": args.folds, "folds": folds}, f,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "split_signers.json"), "w", encoding="utf-8") as f:
        json.dump({"test_users": sorted(test_users)}, f, ensure_ascii=False, indent=1)

    with open(os.path.join(args.out, "metadata.csv"), "w", newline="",
              encoding="utf-8") as f:
        fields = ["id", "label", "label_id_core", "label_id_all", "user_id",
                  "train_flag", "split", "fold", "T", "width", "height",
                  "hand_ratio", "path"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for m in sorted(meta, key=lambda x: (x["label"], x["id"])):
            writer.writerow(m)

    print("\n=== ИТОГ ===")
    print("просмотрено видео:", seen)
    print("сохранено клипов:", len(meta))
    print("пропущено:", dict(skipped))
    missing = sorted(target_ids - found)
    if missing:
        print("не найдено в JSON:", len(missing), missing[:5])
    if meta:
        users = {m["user_id"] for m in meta}
        counts = Counter(m["label"] for m in meta)
        print("слов сохранено:", len(counts), "| исполнителей:", len(users))
        print("мин/макс клипов на слово:", min(counts.values()), "/", max(counts.values()))
        print("train/test:", sum(m["split"] == "train" for m in meta),
              "/", sum(m["split"] == "test" for m in meta))
        lens = sorted(m["T"] for m in meta)
        print("длина: мин", lens[0], "медиана", lens[len(lens) // 2],
              "макс", lens[-1])
        core_counts = {w: counts.get(w, 0) for w in core.values()}
        bad = {w: n for w, n in core_counts.items() if n != 20}
        print("core-слов 24:", len(core_counts), "| не по 20 клипов:", bad or "нет")


if __name__ == "__main__":
    main()
