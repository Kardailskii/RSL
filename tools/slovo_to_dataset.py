# -*- coding: utf-8 -*-
"""Slovo: преобразование MediaPipe-лэндмарков в датасет для классификации.

Вход:
    data/annotations.csv          — метки: attachment_id, text, user_id, train, width, height
    data/slovo_mediapipe.json     — {"<attachment_id>": [кадр, кадр, ...]}, кадр = {"hand 1": [21 {x,y,z}], "hand 2": [...]}

Выход:
    data/slovo_dactyl/<attachment_id>.npz   — hands (T,2,21,3), mask (T,2)
    data/slovo_dactyl/metadata.csv          — id, label, user_id, train, T, width, height, hand_ratio, path
    data/slovo_dactyl/labels.json           — список классов (33 буквы)

Запуск:
    python tools/slovo_to_dataset.py
"""
import csv
import json
import os
import sys

import ijson
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN = os.path.join(ROOT, "data", "annotations.csv")
JSON_PATH = os.path.join(ROOT, "data", "slovo_mediapipe.json")
OUT_DIR = os.path.join(ROOT, "data", "slovo_dactyl")

LETTERS = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
HAND_KEYS = ("hand 1", "hand 2")


def load_annotations():
    rows = {}
    with open(ANN, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["attachment_id"]] = r
    return rows


def frame_to_arrays(frame):
    """Один кадр ({'hand 1': [21 точек], ...}) -> (2,21,3) и (2,) маска."""
    hands = np.zeros((2, 21, 3), np.float32)
    mask = np.zeros(2, np.float32)
    for slot, key in enumerate(HAND_KEYS):
        pts = frame.get(key)
        if not pts or len(pts) != 21:
            continue
        hands[slot] = [[p["x"], p["y"], p.get("z", 0.0)] for p in pts]
        mask[slot] = 1.0
    return hands, mask


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ann = load_annotations()
    print(f"аннотаций: {len(ann)}, букв: {len(LETTERS)}")

    meta = []
    seen = 0
    skipped = {"not_dactyl": 0, "not_in_ann": 0, "bad_frames": 0}
    label_index = {ch: i for i, ch in enumerate(LETTERS)}

    path = os.path.join(OUT_DIR, "metadata.csv")
    with open(path, "w", newline="", encoding="utf-8") as fmeta, \
            open(JSON_PATH, "rb") as fjson:
        writer = csv.writer(fmeta)
        writer.writerow(["attachment_id", "label", "label_id", "user_id", "train",
                         "T", "width", "height", "hand_ratio", "path"])
        for vid, frames in ijson.kvitems(fjson, ""):
            seen += 1
            if seen % 500 == 0:
                print(f"  обработано видео: {seen}, сохранено: {len(meta)}")

            row = ann.get(vid)
            if row is None:
                skipped["not_in_ann"] += 1
                continue
            label = row["text"].strip()
            if label not in label_index:
                skipped["not_dactyl"] += 1
                continue

            try:
                arr = [frame_to_arrays(fr) for fr in frames]
            except Exception as exc:  # noqa: BLE001
                skipped["bad_frames"] += 1
                continue
            if not arr:
                skipped["bad_frames"] += 1
                continue

            hands = np.stack([a[0] for a in arr])   # (T,2,21,3)
            mask = np.stack([a[1] for a in arr])    # (T,2)
            t = hands.shape[0]
            hand_ratio = float(mask.max(axis=1).mean())   # доля кадров хоть с одной рукой

            out = os.path.join(OUT_DIR, vid + ".npz")
            np.savez_compressed(out, hands=hands, mask=mask)
            writer.writerow([vid, label, label_index[label], row["user_id"], row["train"],
                             t, row["width"], row["height"], f"{hand_ratio:.3f}",
                             os.path.relpath(out, ROOT)])
            meta.append({"id": vid, "label": label, "label_id": label_index[label],
                         "user_id": row["user_id"], "train": row["train"], "T": t,
                         "width": int(row["width"]), "height": int(row["height"]),
                         "hand_ratio": hand_ratio})

    with open(os.path.join(OUT_DIR, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): ch for i, ch in enumerate(LETTERS)}, f, ensure_ascii=False, indent=1)

    print("\n=== ИТОГ ===")
    print("просмотрено видео:", seen)
    print("сохранено дактильных:", len(meta))
    print("пропущено:", skipped)
    if meta:
        users = {m["user_id"] for m in meta}
        positive = [m for m in meta if m["hand_ratio"] > 0.5]
        print("исполнителей:", len(users), "| клипов с рукой >50% кадров:", len(positive))
        tt = sum(1 for m in meta if m["train"] == "True")
        print(f"train: {tt} | test: {len(meta) - tt}")
        counts = {}
        for m in meta:
            counts[m["label"]] = counts.get(m["label"], 0) + 1
        print("классов:", len(counts), "| мин/макс примеров на класс:",
              min(counts.values()), "/", max(counts.values()))
        lens = sorted(m["T"] for m in meta)
        print(f"длина клипа: мин {lens[0]}, медиана {lens[len(lens)//2]}, макс {lens[-1]} кадров")
        # signer-disjoint split: каждый исполнитель целиком в один из сетов
        import random
        random.seed(42)
        signers = sorted(users)
        random.shuffle(signers)
        n_test = max(1, round(len(signers) * 0.2))
        test_signers = set(signers[:n_test])
        print(f"\nsigner-disjoint split (наш, 20% исполнителей в test): "
              f"test {len(test_signers)} человек, клипов "
              f"{sum(1 for m in meta if m['user_id'] in test_signers)}")
        with open(os.path.join(OUT_DIR, "split_signers.json"), "w", encoding="utf-8") as f:
            json.dump({"test_users": sorted(test_signers)}, f, ensure_ascii=False, indent=1)
        # проверим, что все буквы есть в обоих сетах
        tr = {m["label"] for m in meta if m["user_id"] not in test_signers}
        te = {m["label"] for m in meta if m["user_id"] in test_signers}
        print("букв в train:", len(tr), "| в test:", len(te),
              "| букв без тестовых примеров:", len(set(LETTERS) - te))


if __name__ == "__main__":
    main()
